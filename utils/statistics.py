"""
Statistical Analysis Utilities Module

This module provides statistical analysis and error calculation functions for keypoint detection results.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Callable

from .geometry_utils import calculate_distance


def calculate_errors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate error metrics and add them to the DataFrame

    Calculates statistical metrics such as Mean Squared Error (MSE), Root Mean Squared Error (RMSE),
    and Mean Absolute Error (MAE), and adds these metrics as new columns to the original DataFrame.

    Args:
        df: DataFrame containing 'Calculated Distance (mm)' and 'Ground Truth (mm)' columns

    Returns:
        New DataFrame with added error metric columns, including:
        - 'Absolute Error (mm)': Absolute error
        - 'Relative Error (%)': Relative error percentage
        - 'Mean Squared Error (MSE)': Mean squared error
        - 'Root Mean Squared Error (RMSE)': Root mean squared error
        - 'Mean Absolute Error (MAE)': Mean absolute error

    Example:
        >>> data = {
        ...     'Calculated Distance (mm)': [10.2, 20.5, 30.1],
        ...     'Ground Truth (mm)': [10.0, 20.0, 30.0]
        ... }
        >>> df = pd.DataFrame(data)
        >>> result_df = calculate_errors(df)
        >>> print(result_df.columns)
        ['Calculated Distance (mm)', 'Ground Truth (mm)', 'Absolute Error (mm)',
         'Relative Error (%)', 'Mean Squared Error (MSE)', ...]
    """
    df['Absolute Error (mm)'] = np.abs(df['Calculated Distance (mm)'] - df['Ground Truth (mm)'])
    df['Relative Error (%)'] = (df['Absolute Error (mm)'] / df['Ground Truth (mm)']) * 100
    mse = np.mean((df['Calculated Distance (mm)'] - df['Ground Truth (mm)']) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(df['Absolute Error (mm)'])

    errors_df = pd.DataFrame({
        'Mean Squared Error (MSE)': [mse] + [np.nan] * (len(df) - 1),
        'Root Mean Squared Error (RMSE)': [rmse] + [np.nan] * (len(df) - 1),
        'Mean Absolute Error (MAE)': [mae] + [np.nan] * (len(df) - 1)
    })

    return pd.concat([df, errors_df], axis=1)


def process_keypoints(
    predict_keypoints_dict: Dict[str, Tuple[float, float]],
    ground_truth_keypoints_dict: Dict[str, Tuple[float, float]],
    skip_keypoints: List[str],
    distance_calculator: Callable = None
) -> pd.DataFrame:
    """
    Process keypoint prediction results and calculate distances to ground truth

    Compares predicted keypoints with ground truth keypoints, calculates distance error for each keypoint,
    and returns a DataFrame containing all information.

    Args:
        predict_keypoints_dict: Predicted keypoints dictionary {keypoint_name: (x, y)}
        ground_truth_keypoints_dict: Ground truth keypoints dictionary {keypoint_name: (x, y)}
        skip_keypoints: List of keypoint names to skip in comparison
        distance_calculator: Optional distance calculation function, defaults to calculate_distance

    Returns:
        DataFrame containing the following columns:
        - 'Keypoints': Keypoint name
        - 'Predicted Coordinate': Predicted coordinates
        - 'Ground Truth Coordinate': Ground truth coordinates
        - 'Distance': Distance between predicted and ground truth points

    Example:
        >>> pred_kp = {'T1': (100, 200), 'T2': (150, 250)}
        >>> gt_kp = {'T1': (102, 198), 'T2': (148, 252)}
        >>> skip = []
        >>> df = process_keypoints(pred_kp, gt_kp, skip)
        >>> print(df)
           Keypoints Predicted Coordinate Ground Truth Coordinate  Distance
        0        T1            (100, 200)              (102, 198)      2.83
        1        T2            (150, 250)              (148, 252)      2.83
        2  Average Distance                                          2.83
    """
    # Use provided distance calculator or default to calculate_distance from utils
    if distance_calculator is None:
        distance_calculator = calculate_distance

    keypoints_list = []
    pred_coord_list = []
    gt_coord_list = []
    distance_list = []

    for key in sorted(predict_keypoints_dict.keys()):
        if key in ground_truth_keypoints_dict and key not in skip_keypoints:
            pred_coord = predict_keypoints_dict[key]
            gt_coord = ground_truth_keypoints_dict[key]
            distance = distance_calculator(pred_coord, gt_coord)
            keypoints_list.append(key)
            pred_coord_list.append(str(pred_coord))
            gt_coord_list.append(str(gt_coord))
            distance_list.append(distance)

    keypoints_list.append('Average Distance')
    mean_distance = np.mean(distance_list)
    distance_list.append(mean_distance)
    pred_coord_list.append('')
    gt_coord_list.append('')

    points_df = pd.DataFrame({
        'Keypoints': keypoints_list,
        'Predicted Coordinate': pred_coord_list,
        'Ground Truth Coordinate': gt_coord_list,
        'Distance': distance_list
    })
    return points_df
