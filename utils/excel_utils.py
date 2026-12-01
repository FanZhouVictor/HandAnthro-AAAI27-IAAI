"""
Excel Operations Utilities Module

This module provides common utility functions for processing Excel worksheets.
"""

from openpyxl.worksheet.worksheet import Worksheet


def adjust_column_width(worksheet: Worksheet) -> None:
    """
    Automatically adjust Excel worksheet column widths to fit content

    Adjusts column widths based on the maximum content length in each column,
    making all content fully visible.

    Args:
        worksheet: openpyxl worksheet object

    Example:
        >>> from openpyxl import Workbook
        >>> wb = Workbook()
        >>> ws = wb.active
        >>> ws['A1'] = "Very Long Content Here"
        >>> adjust_column_width(ws)
        >>> # Column A width is now adjusted to fit the content
    """
    for col in worksheet.columns:
        max_length = 0
        column = col[0].column_letter  # Get the column name
        for cell in col:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(cell.value)
            except:
                pass
        adjusted_width = (max_length + 2)
        worksheet.column_dimensions[column].width = adjusted_width
