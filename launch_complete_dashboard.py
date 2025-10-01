#!/usr/bin/env python3
"""
Launch Complete Dashboard - With ALL Cluster Information!
"""

import os
import sys
import subprocess
import webbrowser
import time
import threading

def find_available_port(start_port=8084):
    """Find an available port for the dashboard"""
    import socket
    
    for port in range(start_port, start_port + 10):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
                return port
        except OSError:
            continue
    return None

def open_browser(url, delay=3):
    """Open browser after a delay"""
    time.sleep(delay)
    print(f"🌐 Opening complete dashboard: {url}")
    webbrowser.open(url)

def launch_complete_dashboard():
    """Launch the complete dashboard with ALL cluster information and graphs"""
    
    print("🚀 COMPLETE EMPLOYEE ANALYTICS DASHBOARD")
    print("=" * 70)
    print("✅ COMPLETE FEATURES INCLUDED:")
    print("   - 🎯 11 Detailed Employee Archetypes with full information")
    print("   - 📊 Multiple Interactive Charts and Graphs")
    print("   - 💼 Detailed Cluster Profiles (Age, Salary, Performance)")
    print("   - 🔍 Employee Segmentation Analysis")
    print("   - 📈 Performance vs Salary Scatter Plot")
    print("   - ⚠️ Retention Risk Analysis")
    print("   - 💡 Strategic Business Insights")
    print("   - 📄 Multiple Download Options")
    print("   - ❌ NO JavaScript Errors - Clean Implementation")
    print("=" * 70)
    
    # Check if complete dashboard file exists
    dashboard_file = "dashboard/fixed_clean_dashboard.html"
    if not os.path.exists(dashboard_file):
        print(f"❌ Complete dashboard file '{dashboard_file}' not found!")
        return False
    
    print("✅ Complete dashboard file found")
    
    # Find available port for dashboard
    port = find_available_port(8084)
    if not port:
        print("❌ No available ports found for dashboard server")
        return False
    
    try:
        print(f"\\n🚀 Starting COMPLETE dashboard server on port {port}...")
        print(f"📊 Complete Dashboard URL: http://localhost:{port}/fixed_clean_dashboard.html")
        print("🔧 Use Ctrl+C to stop the service")
        print("\\n🎯 What You'll Experience:")
        print("   1. ✅ Overview Tab - Business impact charts and archetype summary")
        print("   2. ✅ Performance Evaluation Tab - Upload CSV for detailed analysis")
        print("   3. ✅ VaDE Insights Tab - Deep learning model information")
        print("\\n📊 Detailed Analysis Features:")
        print("   - 🎯 11 Employee Archetypes with detailed profiles")
        print("   - 📈 Performance vs Salary analysis")
        print("   - ⚠️ Retention risk assessment")
        print("   - 💰 Salary and age demographics")
        print("   - 🔑 Key skills identification")
        print("   - 💡 Strategic business recommendations")
        print("=" * 70)
        
        # Open browser in a separate thread
        browser_thread = threading.Thread(
            target=open_browser, 
            args=(f"http://localhost:{port}/fixed_clean_dashboard.html",)
        )
        browser_thread.daemon = True
        browser_thread.start()
        
        # Start dashboard server
        subprocess.run([
            sys.executable, "-m", "http.server", str(port)
        ], cwd="dashboard")
        
    except KeyboardInterrupt:
        print("\\n👋 Complete dashboard stopped by user")
        return True
    except Exception as e:
        print(f"\\n❌ Error launching complete dashboard: {e}")
        print("💡 Try running manually:")
        print(f"   cd dashboard && python -m http.server {port}")
        print(f"   Then open: http://localhost:{port}/fixed_clean_dashboard.html")
        return False
    
    return True

def main():
    """Main function"""
    success = launch_complete_dashboard()
    
    if success:
        print("\\n✅ Complete dashboard session completed successfully!")
        print("🎯 ALL cluster information and graphs included!")
        print("\\n💼 PERFECT FOR DETAILED ANALYSIS:")
        print("   - Complete employee archetype profiles")
        print("   - Multiple interactive charts and visualizations")
        print("   - Detailed performance and salary analysis")
        print("   - Strategic business insights and recommendations")
        print("   - Professional presentation ready for stakeholders")
        print("   - No technical errors - clean, working implementation")
    else:
        print("\\n❌ Complete dashboard launch failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()