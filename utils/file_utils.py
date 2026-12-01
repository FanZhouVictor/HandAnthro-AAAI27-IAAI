"""
File operation utilities.

Provides common file management functions.
"""

import os
from typing import List


def get_file_paths(directory: str) -> List[str]:
    """
    Get a list of all file paths in a directory

    Args:
        directory: Directory path

    Returns:
        List of file paths, returns empty list if an error occurs

    Example:
        >>> file_paths = get_file_paths('/path/to/directory')
        >>> print(file_paths)
        ['/path/to/directory/file1.txt', '/path/to/directory/file2.jpg']
    """
    try:
        items = os.listdir(directory)
        file_paths = [os.path.join(directory, item) for item in items if os.path.isfile(os.path.join(directory, item))]
        return file_paths
    except Exception as e:
        print(f"An error occurred: {e}")
        return []


def delete_files(file_paths):
    """
    Delete multiple files with error handling.

    Args:
        file_paths: List or iterable of file paths to delete.
                   Can skip first and last items if needed (for compatibility).

    Note:
        This function is used in multiple contexts:
        - In hand_perspective_transformation.py: deletes file_paths[1:-1]
        - In remove_hand_background.py: deletes file_paths[0:-1]
        - This unified version deletes based on the range passed to it.

    For backward compatibility with existing code that passes indices,
    the calling code should slice the list appropriately before calling.
    """
    for file_path in file_paths:
        try:
            os.remove(file_path)
            # Optionally uncomment for debugging:
            # print(f"Deleted: {file_path}")
        except FileNotFoundError:
            print(f"File not found: {file_path}")
        except Exception as e:
            print(f"Error deleting file {file_path}: {e}")
