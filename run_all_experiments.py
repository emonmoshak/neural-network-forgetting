"""
Master Script: Run All Experiments
This script runs all experiments in sequence and generates the final report.
"""

import subprocess
import sys
import os


def run_script(script_name, description):
    """
    Run a Python script and handle errors.
    
    Args:
        script_name: Name of the script to run
        description: Description of what the script does
    """
    print("\n" + "=" * 70)
    print(f"RUNNING: {description}")
    print("=" * 70)
    print(f"Script: {script_name}\n")
    
    try:
        # Run the script
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        
        print(f"\n✓ {description} completed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error running {script_name}")
        print(f"Error: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        return False


def main():
    """Main function to run all experiments"""
    print("=" * 70)
    print("NEURAL NETWORK CATASTROPHIC FORGETTING EXPERIMENT")
    print("Running All Experiments")
    print("=" * 70)
    print("\nThis will run the following experiments:")
    print("  1. Task A Training (MNIST digits 0-4)")
    print("  2. Task B Training - Demonstrating Catastrophic Forgetting")
    print("  3. Task B Training with Rehearsal - Mitigation Strategy")
    print("  4. Generate Visualizations and Report")
    print("\nEstimated total time: 10-15 minutes on CPU")
    print("=" * 70)
    
    # Check if we're in the correct directory
    if not os.path.exists('train_task_a.py'):
        print("\nERROR: Please run this script from the project root directory.")
        return
    
    # List of experiments to run
    experiments = [
        ('train_task_a.py', 'Task A Training (digits 0-4)'),
        ('train_task_b.py', 'Task B Training - Catastrophic Forgetting Demo'),
        ('train_with_rehearsal.py', 'Task B with Rehearsal - Mitigation Strategy'),
        ('generate_report.py', 'Generate Visualizations and Report')
    ]
    
    # Run each experiment
    results = []
    for script, description in experiments:
        success = run_script(script, description)
        results.append((description, success))
        
        if not success:
            print(f"\n⚠️  Warning: {description} failed!")
            print("Continuing with remaining experiments...")
    
    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    
    for description, success in results:
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{status}: {description}")
    
    # Check if all succeeded
    all_success = all(success for _, success in results)
    
    if all_success:
        print("\n" + "=" * 70)
        print("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY! 🎉")
        print("=" * 70)
        print("\nGenerated files:")
        print("  📊 results/accuracy_plot.png - Accuracy comparison plot")
        print("  📊 results/loss_plot.png - Forgetting mitigation plot")
        print("  📄 REPORT.md - Comprehensive experiment report")
        print("  🤖 models/ - Trained models and results")
        print("\nNext steps:")
        print("  1. View REPORT.md for detailed analysis")
        print("  2. Check results/ folder for visualizations")
        print("  3. Review the code to understand the implementation")
        print("\n" + "=" * 70)
    else:
        print("\n" + "=" * 70)
        print("⚠️  SOME EXPERIMENTS FAILED")
        print("=" * 70)
        print("Please check the error messages above and try again.")
    
    return all_success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
