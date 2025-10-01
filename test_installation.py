#!/usr/bin/env python3
"""
Test script to verify the Employee Analytics System installation
"""

import sys
import os
import importlib
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'torch', 'tensorflow',
        'xgboost', 'matplotlib', 'seaborn', 'plotly', 'streamlit',
        'shap', 'lime', 'umap', 'fastapi', 'uvicorn', 'joblib'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError as e:
            print(f"  ❌ {package}: {str(e)}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n⚠️  Failed to import: {', '.join(failed_imports)}")
        print("Please install missing packages with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def test_directory_structure():
    """Test if all required directories exist"""
    print("\n🔍 Testing directory structure...")
    
    required_dirs = [
        'src', 'data', 'models', 'results', 'notebooks', 'deployment'
    ]
    
    missing_dirs = []
    
    for dir_name in required_dirs:
        if Path(dir_name).exists():
            print(f"  ✅ {dir_name}/")
        else:
            print(f"  ❌ {dir_name}/ (missing)")
            missing_dirs.append(dir_name)
    
    if missing_dirs:
        print(f"\n⚠️  Missing directories: {', '.join(missing_dirs)}")
        print("Creating missing directories...")
        for dir_name in missing_dirs:
            Path(dir_name).mkdir(exist_ok=True)
            print(f"  ✅ Created {dir_name}/")
    
    return True

def test_source_files():
    """Test if all source files exist"""
    print("\n🔍 Testing source files...")
    
    required_files = [
        'main.py',
        'requirements.txt',
        'src/data_prep.py',
        'src/vade_model.py',
        'src/feature_engineering.py',
        'src/supervised_models.py',
        'src/explainability.py',
        'src/dashboard.py',
        'deployment/Dockerfile',
        'deployment/cloud_setup.md'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing files: {', '.join(missing_files)}")
        return False
    else:
        print("\n✅ All source files found!")
        return True

def test_python_version():
    """Test Python version compatibility"""
    print("\n🔍 Testing Python version...")
    
    version = sys.version_info
    print(f"  Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("  ✅ Python version is compatible")
        return True
    else:
        print("  ❌ Python 3.8+ required")
        return False

def run_quick_test():
    """Run a quick functionality test"""
    print("\n🔍 Running quick functionality test...")
    
    try:
        # Test data generation
        sys.path.append('src')
        from data_prep import DataPreprocessor
        
        print("  ✅ DataPreprocessor can be imported")
        
        # Create a small test dataset
        preprocessor = DataPreprocessor(n_samples=100)
        print("  ✅ DataPreprocessor initialized")
        
        # Test synthetic data generation
        preprocessor.generate_synthetic_data()
        print("  ✅ Synthetic data generation works")
        
        print("\n✅ Quick functionality test passed!")
        return True
        
    except Exception as e:
        print(f"  ❌ Quick test failed: {str(e)}")
        return False

def main():
    """Main test function"""
    print("🚀 Employee Analytics System - Installation Test")
    print("=" * 50)
    
    tests = [
        ("Python Version", test_python_version),
        ("Package Imports", test_imports),
        ("Directory Structure", test_directory_structure),
        ("Source Files", test_source_files),
        ("Quick Functionality", run_quick_test)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} test failed!")
    
    print("\n" + "="*60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Run the complete pipeline: python main.py")
        print("2. Launch the dashboard: streamlit run src/dashboard.py")
        print("3. Check the deployment guide: deployment/cloud_setup.md")
    else:
        print("⚠️  Some tests failed. Please fix the issues before proceeding.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())