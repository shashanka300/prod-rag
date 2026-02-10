"""
pgserver Manager - Embedded PostgreSQL with pgvector
Provides a self-contained, pip-installable PostgreSQL server
"""

import pgserver
import os
from pathlib import Path
from typing import Optional
import time

class PgServerManager:
    """Manages embedded PostgreSQL server using pgserver"""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize pgserver manager
        
        Args:
            data_dir: Directory for PostgreSQL data (default: ./data/pgdata)
        """
        if data_dir is None:
            # Use project data directory
            project_root = Path(__file__).parent.parent.parent
            data_dir = project_root / "data" / "pgdata"
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.server = None
        self.db_uri = None
        
    def start(self) -> str:
        """
        Start PostgreSQL server and return connection URI
        
        Returns:
            Database connection URI
        """
        print(f"🚀 Starting embedded PostgreSQL server...")
        print(f"   Data directory: {self.data_dir}")
        
        # Get server instance (automatically starts if needed)
        self.server = pgserver.get_server(str(self.data_dir))
        
        # Wait a moment for server to be ready
        time.sleep(2)
        
        # Get connection URI
        self.db_uri = self.server.get_uri()
        print(f"   ✓ Server started")
        print(f"   Connection URI: {self.db_uri}")
        
        # Enable pgvector extension
        self._enable_pgvector()
        
        return self.db_uri
    
    def _enable_pgvector(self):
        """Enable pgvector extension"""
        try:
            result = self.server.psql('CREATE EXTENSION IF NOT EXISTS vector;')
            print(f"   ✓ pgvector extension enabled")
        except Exception as e:
            print(f"   ⚠ Warning enabling pgvector: {e}")
    
    def get_uri(self) -> str:
        """Get database connection URI"""
        if self.db_uri is None:
            return self.start()
        return self.db_uri
    
    def execute_sql(self, sql: str) -> str:
        """
        Execute SQL command using psql
        
        Args:
            sql: SQL command to execute
            
        Returns:
            Command output
        """
        if self.server is None:
            self.start()
        return self.server.psql(sql)
    
    def cleanup(self):
        """Cleanup server (optional - auto-cleanup on exit)"""
        if self.server:
            self.server.cleanup()
            print("   ✓ Server stopped")
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - auto cleanup"""
        # pgserver handles cleanup automatically
        pass


# Global server instance
_global_server = None

def get_global_server(data_dir: Optional[str] = None) -> PgServerManager:
    """
    Get or create global pgserver instance
    
    Args:
        data_dir: Data directory (optional)
        
    Returns:
        PgServerManager instance
    """
    global _global_server
    if _global_server is None:
        _global_server = PgServerManager(data_dir)
        _global_server.start()
    return _global_server

# Made with Bob
