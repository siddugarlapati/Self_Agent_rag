"""
Cleanup script to remove old Chroma DB files.

Run with: python cleanup.py
"""

import shutil
from pathlib import Path

def cleanup_chroma_db():
    """Remove old Chroma database files"""
    
    # Look for chroma directories
    patterns = ["chroma_db", "chroma", ".chroma"]
    
    removed = []
    for pattern in patterns:
        for path in Path(".").rglob(pattern):
            if path.is_dir():
                try:
                    shutil.rmtree(path)
                    removed.append(str(path))
                    print(f"✓ Removed: {path}")
                except Exception as e:
                    print(f"✗ Couldn't remove {path}: {e}")
    
    # Also clean cache
    cache_dir = Path(".cache")
    if cache_dir.exists():
        try:
            shutil.rmtree(cache_dir)
            removed.append(str(cache_dir))
            print(f"✓ Removed cache: {cache_dir}")
        except Exception as e:
            print(f"✗ Couldn't remove cache: {e}")
    
    if not removed:
        print("No files to clean up!")
    else:
        print(f"\nCleaned up {len(removed)} items")

if __name__ == "__main__":
    print("Cleaning up old database files...")
    print()
    cleanup_chroma_db()
