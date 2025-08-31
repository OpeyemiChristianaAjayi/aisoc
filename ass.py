import chromadb
import uuid
import json
from datetime import datetime
from typing import List, Dict, Tuple, Optional
# from .config import CHROMADB_HOST, CHROMADB_PORT, CHROMADB_SSL
from src.config import CHROMADB_HOST, CHROMADB_PORT, CHROMADB_SSL
from src.loghandler import set_logger
from src.exceptions import ChromaConnectionError, ChromaCollectionError

# Initialize logger using your existing setup
logger = set_logger(to_console=True)

class ChatHistoryManager:
    """
    ChromaDB-based chat history manager that integrates with your existing architecture.
    Uses a separate collection for chat history to avoid conflicts with document embeddings.
    """
    
    def __init__(self):
        """Initialize ChromaDB client using your existing configuration."""
        self.client = self._init_chroma_client()
        self.collection_name = "aisoc-chat-history"
        self.collection = self._get_or_create_collection()
    
    def _init_chroma_client(self):
        """Initialize ChromaDB client using your existing configuration."""
        try:
            logger.info("Initializing ChromaDB client for chat history...")
            
            if CHROMADB_SSL:
                client = chromadb.HttpClient(
                    host=CHROMADB_HOST,
                    port=CHROMADB_PORT,
                    ssl=True
                )
            else:
                client = chromadb.HttpClient(host=CHROMADB_HOST)
            
            logger.info("ChromaDB client initialized successfully for chat history")
            return client
            
        except Exception as e:
            message = f"Error connecting to ChromaDB for chat history: {e}"
            logger.error(message)
            raise ChromaConnectionError(message)
    
    def _get_or_create_collection(self):
        """Get or create the chat history collection."""
        try:
            collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=None,  # We'll handle embeddings manually
                metadata={"hnsw": "cosine", "description": "Chat history message pairs"}
            )
            logger.info(f"Chat history collection ready: {self.collection_name}")
            return collection
            
        except Exception as e:
            message = f"Error creating chat history collection: {e}"
            logger.error(message)
            raise ChromaCollectionError(message)

def upsert_message_pair(
    chat_uid: str, 
    user_query: str, 
    assistant_response: str,
    chat_history_manager: Optional[ChatHistoryManager] = None
) -> str:
    """
    Upsert a message pair (user query + assistant response) into ChromaDB.
    
    Args:
        chat_uid: Unique identifier for the chat session
        user_query: The user's input message
        assistant_response: The assistant's response message
        chat_history_manager: Optional ChatHistoryManager instance
        
    Returns:
        str: The unique document ID for this message pair
    """
    if chat_history_manager is None:
        chat_history_manager = ChatHistoryManager()
    
    try:
        # Generate unique document ID
        timestamp = datetime.utcnow()
        doc_id = f"chat-{chat_uid}-{uuid.uuid4().hex[:8]}-{int(timestamp.timestamp())}"
        
        # Create the document content
        # Format similar to your existing chat memory structure
        message_pair_content = f"User: {user_query}\nAssistant: {assistant_response}"
        
        # Create comprehensive metadata
        metadata = {
            "chat_uid": chat_uid,
            "timestamp": timestamp.isoformat(),
            "message_type": "pair",
            "user_query": user_query,
            "assistant_response": assistant_response,
            "query_length": len(user_query),
            "response_length": len(assistant_response),
            "total_length": len(message_pair_content),
            "created_at": timestamp.isoformat()
        }
        
        # Upsert to ChromaDB collection
        chat_history_manager.collection.upsert(
            ids=[doc_id],
            documents=[message_pair_content],
            metadatas=[metadata]
        )
        
        logger.info(f"Successfully upserted message pair for chat {chat_uid}, doc_id: {doc_id}")
        return doc_id
        
    except Exception as e:
        logger.error(f"Failed to upsert message pair for chat {chat_uid}: {str(e)}")
        raise ChromaCollectionError(f"Error upserting message pair: {str(e)}")

def retrieve_all_message_pairs(
    chat_uid: str,
    chat_history_manager: Optional[ChatHistoryManager] = None,
    limit: Optional[int] = None,
    include_metadata: bool = True
) -> List[Dict]:
    """
    Retrieve all message pairs for a specific chat session in their entirety.
    
    Args:
        chat_uid: Unique identifier for the chat session
        chat_history_manager: Optional ChatHistoryManager instance
        limit: Optional limit on number of message pairs to return
        include_metadata: Whether to include full metadata in results
        
    Returns:
        List[Dict]: List of message pairs sorted by timestamp (oldest first)
    """
    if chat_history_manager is None:
        chat_history_manager = ChatHistoryManager()
    
    try:
        # Query all message pairs for this chat_uid
        results = chat_history_manager.collection.get(
            where={
                "chat_uid": chat_uid, 
                "message_type": "pair"
            },
            include=["metadatas", "documents"]
        )
        
        if not results['ids']:
            logger.info(f"No chat history found for chat_uid: {chat_uid}")
            return []
        
        # Process and structure the results
        message_pairs = []
        for i, doc_id in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            document = results['documents'][i]
            
            # Create structured message pair
            message_pair = {
                "doc_id": doc_id,
                "chat_uid": metadata["chat_uid"],
                "timestamp": metadata["timestamp"],
                "user_query": metadata["user_query"],
                "assistant_response": metadata["assistant_response"],
                "combined_content": document
            }
            
            # Add additional metadata if requested
            if include_metadata:
                message_pair.update({
                    "query_length": metadata.get("query_length", 0),
                    "response_length": metadata.get("response_length", 0),
                    "total_length": metadata.get("total_length", 0),
                    "created_at": metadata.get("created_at", metadata["timestamp"])
                })
            
            message_pairs.append(message_pair)
        
        # Sort by timestamp (oldest first)
        message_pairs.sort(key=lambda x: x["timestamp"])
        
        # Apply limit if specified
        if limit and limit > 0:
            message_pairs = message_pairs[-limit:]  # Get most recent N pairs
        
        logger.info(f"Retrieved {len(message_pairs)} message pairs for chat {chat_uid}")
        return message_pairs
        
    except Exception as e:
        logger.error(f"Failed to retrieve chat history for chat {chat_uid}: {str(e)}")
        raise ChromaCollectionError(f"Error retrieving message pairs: {str(e)}")

def get_formatted_chat_history(
    chat_uid: str,
    chat_history_manager: Optional[ChatHistoryManager] = None,
    max_pairs: int = 10
) -> str:
    """
    Retrieve chat history formatted as a string for use with ChatMemoryBuffer.
    
    Args:
        chat_uid: Unique identifier for the chat session
        chat_history_manager: Optional ChatHistoryManager instance
        max_pairs: Maximum number of recent message pairs to include
        
    Returns:
        str: Formatted chat history string
    """
    try:
        message_pairs = retrieve_all_message_pairs(
            chat_uid=chat_uid,
            chat_history_manager=chat_history_manager,
            limit=max_pairs,
            include_metadata=False
        )
        
        if not message_pairs:
            return ""
        
        # Format as conversation history
        formatted_history = []
        for pair in message_pairs:
            formatted_history.append(f"User: {pair['user_query']}")
            formatted_history.append(f"Assistant: {pair['assistant_response']}")
        
        return "\n".join(formatted_history)
        
    except Exception as e:
        logger.error(f"Failed to format chat history for chat {chat_uid}: {str(e)}")
        return ""

def get_chat_session_stats(
    chat_uid: str,
    chat_history_manager: Optional[ChatHistoryManager] = None
) -> Dict:
    """
    Get statistics about a chat session.
    
    Args:
        chat_uid: Unique identifier for the chat session
        chat_history_manager: Optional ChatHistoryManager instance
        
    Returns:
        Dict: Statistics about the chat session
    """
    try:
        message_pairs = retrieve_all_message_pairs(
            chat_uid=chat_uid,
            chat_history_manager=chat_history_manager,
            include_metadata=True
        )
        
        if not message_pairs:
            return {
                "chat_uid": chat_uid,
                "total_pairs": 0,
                "total_characters": 0,
                "total_tokens_estimate": 0,
                "first_message": None,
                "last_message": None
            }
        
        total_chars = sum(pair["total_length"] for pair in message_pairs)
        # Rough token estimate (4 chars per token average for most models)
        total_tokens_estimate = total_chars // 4
        
        stats = {
            "chat_uid": chat_uid,
            "total_pairs": len(message_pairs),
            "total_characters": total_chars,
            "total_tokens_estimate": total_tokens_estimate,
            "first_message": message_pairs[0]["timestamp"],
            "last_message": message_pairs[-1]["timestamp"],
            "avg_query_length": sum(pair["query_length"] for pair in message_pairs) / len(message_pairs),
            "avg_response_length": sum(pair["response_length"] for pair in message_pairs) / len(message_pairs)
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get chat statistics for {chat_uid}: {str(e)}")
        raise

# Example usage and testing
def test_chat_history_functions():
    """
    Test the chat history functions with example data.
    """
    print("Testing ChromaDB Chat History Functions...")
    
    # Initialize manager
    chat_manager = ChatHistoryManager()
    test_chat_uid = "test_session_001"
    
    # Test upserting message pairs
    print("\n1. Testing upsert_message_pair...")
    
    doc_id1 = upsert_message_pair(
        chat_uid=test_chat_uid,
        user_query="What is RAG in AI?",
        assistant_response="RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval with text generation to provide more accurate and contextual responses.",
        chat_history_manager=chat_manager
    )
    print(f"Upserted message pair 1: {doc_id1}")
    
    doc_id2 = upsert_message_pair(
        chat_uid=test_chat_uid,
        user_query="How does ChromaDB work?",
        assistant_response="ChromaDB is an open-source vector database that stores embeddings and enables semantic search. It's designed for AI applications that need to retrieve relevant information based on similarity.",
        chat_history_manager=chat_manager
    )
    print(f"Upserted message pair 2: {doc_id2}")
    
    doc_id3 = upsert_message_pair(
        chat_uid=test_chat_uid,
        user_query="Can you explain the benefits of using vector databases?",
        assistant_response="Vector databases like ChromaDB offer several benefits: fast semantic search, scalable storage of high-dimensional data, and the ability to find similar content even when exact keyword matches don't exist.",
        chat_history_manager=chat_manager
    )
    print(f"Upserted message pair 3: {doc_id3}")
    
    # Test retrieving all message pairs
    print("\n2. Testing retrieve_all_message_pairs...")
    
    all_pairs = retrieve_all_message_pairs(
        chat_uid=test_chat_uid,
        chat_history_manager=chat_manager
    )
    
    print(f"Retrieved {len(all_pairs)} message pairs:")
    for i, pair in enumerate(all_pairs, 1):
        print(f"\n--- Message Pair {i} ---")
        print(f"Doc ID: {pair['doc_id']}")
        print(f"Timestamp: {pair['timestamp']}")
        print(f"User Query: {pair['user_query']}")
        print(f"Assistant Response: {pair['assistant_response'][:100]}...")
        if pair.get('query_length'):
            print(f"Lengths: Query={pair['query_length']}, Response={pair['response_length']}")
    
    # Test formatted history
    print("\n3. Testing get_formatted_chat_history...")
    formatted_history = get_formatted_chat_history(
        chat_uid=test_chat_uid,
        chat_history_manager=chat_manager,
        max_pairs=2
    )
    print("Formatted history (last 2 pairs):")
    print(formatted_history)
    
    # Test statistics
    print("\n4. Testing get_chat_session_stats...")
    stats = get_chat_session_stats(
        chat_uid=test_chat_uid,
        chat_history_manager=chat_manager
    )
    print("Chat session statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

# Integration helper functions for your existing codebase
def store_chat_interaction(chat_uid: str, user_query: str, assistant_response: str):
    """
    Convenience function to store a chat interaction.
    This can be called from your generate_response function.
    
    Args:
        chat_uid: Chat session identifier
        user_query: User's input
        assistant_response: Assistant's response
    """
    try:
        chat_manager = ChatHistoryManager()
        doc_id = upsert_message_pair(
            chat_uid=chat_uid,
            user_query=user_query,
            assistant_response=assistant_response,
            chat_history_manager=chat_manager
        )
        logger.info(f"Stored chat interaction: {doc_id}")
        return doc_id
    except Exception as e:
        logger.error(f"Failed to store chat interaction: {str(e)}")
        # Don't raise - chat history storage failure shouldn't break the main flow
        return None

def get_chat_context_for_memory_buffer(chat_uid: str, max_recent_pairs: int = 5) -> str:
    """
    Get formatted chat history that can be used to initialize or update ChatMemoryBuffer.
    
    Args:
        chat_uid: Chat session identifier
        max_recent_pairs: Number of recent message pairs to include
        
    Returns:
        str: Formatted chat history suitable for ChatMemoryBuffer
    """
    try:
        return get_formatted_chat_history(
            chat_uid=chat_uid,
            max_pairs=max_recent_pairs
        )
    except Exception as e:
        logger.error(f"Failed to get chat context: {str(e)}")
        return ""

def cleanup_old_chat_history(days_to_keep: int = 30):
    """
    Cleanup old chat history entries (optional utility function).
    
    Args:
        days_to_keep: Number of days of history to keep
    """
    try:
        chat_manager = ChatHistoryManager()
        cutoff_date = datetime.utcnow().timestamp() - (days_to_keep * 24 * 3600)
        
        # Get all entries
        all_results = chat_manager.collection.get(include=["metadatas"])
        
        # Find old entries
        old_ids = []
        for i, metadata in enumerate(all_results['metadatas']):
            timestamp_str = metadata.get('timestamp', '')
            if timestamp_str:
                timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                if timestamp.timestamp() < cutoff_date:
                    old_ids.append(all_results['ids'][i])
        
        if old_ids:
            chat_manager.collection.delete(ids=old_ids)
            logger.info(f"Cleaned up {len(old_ids)} old chat history entries")
        else:
            logger.info("No old chat history entries to cleanup")
            
    except Exception as e:
        logger.error(f"Failed to cleanup old chat history: {str(e)}")

if __name__ == "__main__":
    # Run tests
    test_chat_history_functions()