"""
Diagnostic script to check environment compatibility.
"""

import sys
import subprocess

def check_package(package_name):
    """Check if a package is installed and get its version."""
    try:
        __import__(package_name)
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'show', package_name],
            capture_output=True,
            text=True
        )
        for line in result.stdout.split('\n'):
            if line.startswith('Version:'):
                return line.split(': ')[1]
        return "Unknown"
    except ImportError:
        return "Not installed"

def main():
    print("\n" + "="*60)
    print("ENVIRONMENT DIAGNOSTIC REPORT")
    print("="*60)
    
    print(f"\nPython version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    
    packages = [
        'tensorflow',
        'keras',
        'numpy',
        'matplotlib',
        'sklearn',
        'seaborn',
        'pandas',
        'PIL',
        'cv2',
        'pyparsing',
        'httplib2'
    ]
    
    print("\nPackage versions:")
    print("-" * 40)
    for package in packages:
        version = check_package(package)
        status = "✓" if version != "Not installed" else "✗"
        print(f"{status} {package:20s}: {version}")
    
    print("\n" + "="*60)
    print("\nRecommended fix commands:")
    print("-" * 40)
    print("1. pip install --upgrade pyparsing")
    print("2. pip install --upgrade httplib2")
    print("3. Or create a fresh virtual environment:")
    print("   python -m venv mnist_env")
    print("   mnist_env\\Scripts\\activate  (Windows)")
    print("   source mnist_env/bin/activate  (Linux/Mac)")
    print("   pip install tensorflow==2.12.0 keras==2.12.0 numpy==1.23.5")
    print("="*60)

if __name__ == "__main__":
    main()