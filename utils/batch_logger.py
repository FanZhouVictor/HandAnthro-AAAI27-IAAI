"""
Batch Processing Logger for Hand Measurement Pipeline.

This module provides comprehensive logging for batch image processing,
including per-image results, timing statistics, error tracking, and
real-time progress updates.

Author: HandAnthro authors
Date: 2026-01-23
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class BatchProcessingLogger:
    """
    Comprehensive logger for batch image processing.
    
    Tracks success/failure, execution time, error messages, and generates
    structured logs in both JSON and human-readable formats.
    
    Features:
    - Per-image result tracking
    - Real-time progress updates
    - Error classification
    - Running statistics
    - Multiple output formats (JSON, TXT, Console)
    
    Example:
        logger = BatchProcessingLogger(
            output_dir="sample_output/with_post_processing",
            input_dir="sample_input",
            total_images=10
        )
        
        logger.track_success("image1.jpg", 12.3)
        logger.track_failure("image2.jpg", "MediaPipe failed", "mediapipe_failure", 8.5)
        logger.finalize()
    """
    
    def __init__(
        self,
        output_dir: str,
        input_dir: str,
        total_images: int,
        paper_detection_method: str = "adaptive",
        enable_post_processing: bool = True
    ):
        """
        Initialize batch processing logger.
        
        Args:
            output_dir: Base output directory (e.g., "sample_output/with_post_processing")
            input_dir: Input directory path
            total_images: Total number of images to process
            paper_detection_method: Paper detection method being used
            enable_post_processing: Whether post-processing is enabled
        """
        self.output_dir = Path(output_dir)
        self.input_dir = input_dir
        self.total_images = total_images
        self.paper_detection_method = paper_detection_method
        self.enable_post_processing = enable_post_processing
        
        # Create batch_logs directory
        self.log_dir = self.output_dir / "batch_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate timestamp for filenames
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Define log file paths
        self.json_log_path = self.log_dir / f"processing_log_{self.timestamp}.json"
        self.summary_log_path = self.log_dir / f"processing_summary_{self.timestamp}.txt"
        
        # Tracking data
        self.start_time = time.time()
        self.end_time = None
        self.results: List[Dict] = []
        self.current_index = 0
        
        # Statistics
        self.stats = {
            "total": total_images,
            "successful": 0,
            "failed": 0,
            "total_time": 0.0
        }
        
        # Error breakdown
        self.error_counts: Dict[str, int] = {}
        
        # Print initial header
        self._print_header()
    
    def _print_header(self):
        """Print initial processing header."""
        mode = "with post-processing (A3)" if self.enable_post_processing else "without post-processing (A2)"
        print("\n" + "=" * 80)
        print("BATCH PROCESSING - LOGGING ENABLED")
        print("=" * 80)
        print(f"Input:  {self.input_dir}")
        print(f"Output: {self.output_dir}")
        print(f"Mode:   {mode}")
        print(f"Paper Detection: {self.paper_detection_method}")
        print(f"Total Images: {self.total_images}")
        print(f"Log Directory: {self.log_dir}")
        print("=" * 80)
    
    def track_success(
        self,
        image_name: str,
        execution_time: float,
        output_path: Optional[str] = None,
        stage_timings: Optional[Dict[str, float]] = None
    ):
        """
        Track a successful image processing.
        
        Args:
            image_name: Name of the processed image
            execution_time: Execution time in seconds
            output_path: Optional path to output directory
            stage_timings: Optional dict with stage-wise timings
        """
        self.current_index += 1
        self.stats["successful"] += 1
        self.stats["total_time"] += execution_time
        
        result = {
            "image_name": image_name,
            "status": "success",
            "execution_time_seconds": round(execution_time, 2),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "output_path": output_path
        }
        
        # Add stage timings if provided
        if stage_timings:
            result["stage_timings"] = {
                "perspective_transform_seconds": round(stage_timings.get('perspective_transform', 0.0), 2),
                "background_removal_seconds": round(stage_timings.get('background_removal', 0.0), 2),
                "inference_and_results_seconds": round(stage_timings.get('inference_and_results', 0.0), 2)
            }
        
        self.results.append(result)
        self._print_progress(image_name, "success", execution_time)
        self._save_json_log()  # Save incrementally
    
    def track_failure(
        self,
        image_name: str,
        error_message: str,
        error_type: str,
        execution_time: float,
        stage_timings: Optional[Dict[str, float]] = None
    ):
        """
        Track a failed image processing.
        
        Args:
            image_name: Name of the failed image
            error_message: Error message description
            error_type: Error type category (e.g., "mediapipe_failure")
            execution_time: Execution time before failure in seconds
            stage_timings: Optional dict with stage-wise timings (partial if failed mid-process)
        """
        self.current_index += 1
        self.stats["failed"] += 1
        self.stats["total_time"] += execution_time
        
        # Update error counts
        if error_type not in self.error_counts:
            self.error_counts[error_type] = 0
        self.error_counts[error_type] += 1
        
        result = {
            "image_name": image_name,
            "status": "failed",
            "execution_time_seconds": round(execution_time, 2),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error_type": error_type,
            "error_message": error_message
        }
        
        # Add stage timings if provided (may be partial for failed images)
        if stage_timings:
            result["stage_timings"] = {
                "perspective_transform_seconds": round(stage_timings.get('perspective_transform', 0.0), 2),
                "background_removal_seconds": round(stage_timings.get('background_removal', 0.0), 2),
                "inference_and_results_seconds": round(stage_timings.get('inference_and_results', 0.0), 2)
            }
        
        self.results.append(result)
        self._print_progress(image_name, "failed", execution_time, error_type)
        self._save_json_log()  # Save incrementally
    
    def _print_progress(
        self,
        image_name: str,
        status: str,
        execution_time: float,
        error_type: Optional[str] = None
    ):
        """Print real-time progress update."""
        success_rate = (self.stats["successful"] / self.current_index) * 100
        avg_time = self.stats["total_time"] / self.current_index
        
        if status == "success":
            status_icon = "✓"
            status_color = "Success"
            status_detail = f"({execution_time:.1f}s)"
        else:
            status_icon = "✗"
            status_color = "Failed"
            status_detail = f"({execution_time:.1f}s) - {error_type}"
        
        print(f"\n[{self.current_index}/{self.total_images}] {image_name}")
        print(f"      {status_icon} {status_color} {status_detail}")
        print(f"      Running: {self.stats['successful']}/{self.current_index} successful " +
              f"({success_rate:.1f}%) | Avg: {avg_time:.1f}s/image")
    
    def _save_json_log(self):
        """Save current results to JSON log (incremental save)."""
        log_data = {
            "batch_info": {
                "start_time": datetime.fromtimestamp(self.start_time).strftime("%Y-%m-%d %H:%M:%S"),
                "status": "in_progress" if self.end_time is None else "completed",
                "input_directory": self.input_dir,
                "output_directory": str(self.output_dir),
                "paper_detection_method": self.paper_detection_method,
                "post_processing_enabled": self.enable_post_processing
            },
            "summary": {
                "total_images": self.stats["total"],
                "processed": self.current_index,
                "successful": self.stats["successful"],
                "failed": self.stats["failed"],
                "success_rate": round((self.stats["successful"] / self.current_index * 100) if self.current_index > 0 else 0, 2),
                "average_time_per_image": round(self.stats["total_time"] / self.current_index, 2) if self.current_index > 0 else 0
            },
            "error_breakdown": self.error_counts,
            "results": self.results
        }
        
        # Add end time if finalized
        if self.end_time is not None:
            log_data["batch_info"]["end_time"] = datetime.fromtimestamp(self.end_time).strftime("%Y-%m-%d %H:%M:%S")
            log_data["batch_info"]["total_duration_seconds"] = round(self.end_time - self.start_time, 2)
        
        with open(self.json_log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
    
    def finalize(self):
        """
        Finalize logging and generate summary report.
        
        Call this after all images have been processed.
        """
        self.end_time = time.time()
        total_duration = self.end_time - self.start_time
        
        # Save final JSON log
        self._save_json_log()
        
        # Generate text summary
        self._generate_text_summary(total_duration)
        
        # Print final summary
        self._print_final_summary(total_duration)
    
    def _generate_text_summary(self, total_duration: float):
        """Generate human-readable text summary."""
        success_rate = (self.stats["successful"] / self.stats["total"] * 100) if self.stats["total"] > 0 else 0
        avg_time = self.stats["total_time"] / self.current_index if self.current_index > 0 else 0
        
        # Format duration
        duration_str = self._format_duration(total_duration)
        
        with open(self.summary_log_path, 'w', encoding='utf-8') as f:
            # Header
            f.write("=" * 80 + "\n")
            f.write("BATCH PROCESSING SUMMARY\n")
            f.write("=" * 80 + "\n")
            f.write(f"Start Time:           {datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"End Time:             {datetime.fromtimestamp(self.end_time).strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Duration:       {total_duration:.1f} seconds ({duration_str})\n")
            f.write("\n")
            f.write(f"Input Directory:      {self.input_dir}\n")
            f.write(f"Output Directory:     {self.output_dir}\n")
            f.write(f"Paper Detection:      {self.paper_detection_method}\n")
            mode = "A3 (with post-processing)" if self.enable_post_processing else "A2 (without post-processing)"
            f.write(f"Processing Mode:      {mode}\n")
            f.write("\n")
            
            # Results
            f.write("=" * 80 + "\n")
            f.write("RESULTS\n")
            f.write("=" * 80 + "\n")
            f.write(f"Total Images:         {self.stats['total']}\n")
            f.write(f"Successful:           {self.stats['successful']}  ({success_rate:.1f}%)\n")
            f.write(f"Failed:               {self.stats['failed']}  ({100-success_rate:.1f}%)\n")
            f.write("\n")
            f.write(f"Average Time:         {avg_time:.2f} seconds per image\n")
            f.write(f"Total Time:           {total_duration:.1f} seconds\n")
            f.write("\n")
            
            # Error breakdown
            if self.error_counts:
                f.write("=" * 80 + "\n")
                f.write("ERROR BREAKDOWN\n")
                f.write("=" * 80 + "\n")
                for error_type, count in sorted(self.error_counts.items()):
                    error_label = self._format_error_type(error_type)
                    f.write(f"{error_label:<40} {count} image(s)\n")
                f.write("\n")
            
            # Successful images
            successful_results = [r for r in self.results if r["status"] == "success"]
            if successful_results:
                f.write("=" * 80 + "\n")
                f.write(f"SUCCESSFUL IMAGES ({len(successful_results)})\n")
                f.write("=" * 80 + "\n")
                for result in successful_results:
                    f.write(f"✓ {result['image_name']:<50} ({result['execution_time_seconds']:.1f}s)\n")
                f.write("\n")
            
            # Failed images
            failed_results = [r for r in self.results if r["status"] == "failed"]
            if failed_results:
                f.write("=" * 80 + "\n")
                f.write(f"FAILED IMAGES ({len(failed_results)})\n")
                f.write("=" * 80 + "\n")
                for result in failed_results:
                    error_label = self._format_error_type(result['error_type'])
                    f.write(f"✗ {result['image_name']:<50} ({result['execution_time_seconds']:.1f}s)\n")
                    f.write(f"  Error: {result['error_message']}\n")
                    f.write(f"  Type:  {error_label}\n")
                    f.write("\n")
            
            # Footer
            f.write("=" * 80 + "\n")
            f.write(f"Logs saved to: {self.log_dir}\n")
            f.write("=" * 80 + "\n")
    
    def _print_final_summary(self, total_duration: float):
        """Print final summary to console."""
        success_rate = (self.stats["successful"] / self.stats["total"] * 100) if self.stats["total"] > 0 else 0
        avg_time = self.stats["total_time"] / self.current_index if self.current_index > 0 else 0
        duration_str = self._format_duration(total_duration)
        
        print("\n" + "=" * 80)
        print("BATCH PROCESSING COMPLETE")
        print("=" * 80)
        print(f"\nTotal:     {self.stats['total']} images")
        print(f"Success:   {self.stats['successful']} images ({success_rate:.1f}%)")
        
        if self.stats['failed'] > 0:
            print(f"Failed:    {self.stats['failed']} images ({100-success_rate:.1f}%)")
            print("\nError Breakdown:")
            for error_type, count in sorted(self.error_counts.items()):
                error_label = self._format_error_type(error_type)
                print(f"  - {error_label}: {count} image(s)")
        
        print(f"\nAvg Time:  {avg_time:.2f} seconds per image")
        print(f"Total:     {total_duration:.1f} seconds ({duration_str})")
        
        print(f"\n📊 Logs saved to: {self.log_dir}/")
        print(f"   - {self.json_log_path.name}")
        print(f"   - {self.summary_log_path.name}")
        print("=" * 80 + "\n")
    
    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration in human-readable format."""
        minutes, secs = divmod(int(seconds), 60)
        hours, minutes = divmod(minutes, 60)
        
        if hours > 0:
            return f"{hours}h {minutes}m {secs}s"
        elif minutes > 0:
            return f"{minutes}m {secs}s"
        else:
            return f"{secs}s"
    
    @staticmethod
    def _format_error_type(error_type: str) -> str:
        """Format error type for display."""
        error_labels = {
            "perspective_transform_failure": "Perspective Transform Failed",
            "mediapipe_failure": "MediaPipe Hand Detection Failed",
            "keypoint_prediction_failure": "Keypoint Prediction Failed",
            "background_removal_failure": "Background Removal Failed",
            "file_io_error": "File I/O Error",
            "unknown_error": "Unknown Error"
        }
        return error_labels.get(error_type, error_type.replace("_", " ").title())
    
    def get_statistics(self) -> Dict:
        """
        Get current statistics.
        
        Returns:
            Dictionary with current processing statistics
        """
        return {
            "total": self.stats["total"],
            "processed": self.current_index,
            "successful": self.stats["successful"],
            "failed": self.stats["failed"],
            "success_rate": (self.stats["successful"] / self.current_index * 100) if self.current_index > 0 else 0,
            "average_time": self.stats["total_time"] / self.current_index if self.current_index > 0 else 0
        }
