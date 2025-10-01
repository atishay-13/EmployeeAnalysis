#!/usr/bin/env python3
"""
Launch Employee Details Dashboard - Individual Employee Breakdown!
"""

import os
import sys
import subprocess
import webbrowser
import time
import threading

def find_available_port(start_port=8086):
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
    print(f"🌐 Opening employee details dashboard: {url}")
    webbrowser.open(url)

def launch_employee_details_dashboard():
    """Launch the dashboard with individual employee details showing promotion, bonus, demotion"""
    
    print("🚀 EMPLOYEE DETAILS DASHBOARD - INDIVIDUAL BREAKDOWN")
    print("=" * 80)
    print("✅ COMPLETE INDIVIDUAL EMPLOYEE INFORMATION:")
    print("   - 👥 Individual Employee Details Tab")
    print("   - 🎉 List of ALL Promoted Employees (with names & details)")
    print("   - 💰 List of ALL Bonus Recipients (with names & details)")
    print("   - ⚠️ List of ALL Demoted Employees (with names & details)")
    print("   - 📊 Complete Employee Database with Search & Filters")
    print("   - 🔍 Search by Name, Department, or Archetype")
    print("   - 📋 Filter by Department or Status (Promoted/Bonus/Demoted)")
    print("   - 📈 All 19 Employee Archetypes with Career Progression Data")
    print("   - 📊 6 Interactive Charts and Visualizations")
    print("=" * 80)
    print("👥 WHAT YOU'LL SEE IN EMPLOYEE DETAILS TAB:")
    print("   - 🎉 Promoted Employees: Names, IDs, Performance, Salary, Archetype")
    print("   - 💰 Bonus Recipients: Names, IDs, Performance, Salary, Archetype")
    print("   - ⚠️ Demoted Employees: Names, IDs, Performance, Salary, Archetype")
    print("   - 📊 Searchable Employee Database with ALL individual records")
    print("   - 🔍 Filter employees by promotion/bonus/demotion status")
    print("   - 📋 Complete employee information including:")
    print("     • Employee ID and Name")
    print("     • Department and Performance Score")
    print("     • Salary and Years at Company")
    print("     • Training Hours and Key Skills")
    print("     • Promotion/Bonus/Demotion Status")
    print("     • Employee Archetype Classification")
    print("=" * 80)
    
    # Check if dashboard file exists
    dashboard_file = "dashboard/fixed_clean_dashboard.html"
    if not os.path.exists(dashboard_file):
        print(f"❌ Employee details dashboard file '{dashboard_file}' not found!")
        return False
    
    print("✅ Employee details dashboard file found")
    
    # Find available port for dashboard
    port = find_available_port(8086)
    if not port:
        print("❌ No available ports found for dashboard server")
        return False
    
    try:
        print(f"\\n🚀 Starting EMPLOYEE DETAILS dashboard server on port {port}...")
        print(f"👥 Employee Details Dashboard URL: http://localhost:{port}/fixed_clean_dashboard.html")
        print("🔧 Use Ctrl+C to stop the service")
        print("\\n🎯 How to Use:")
        print("   1. ✅ Overview Tab - See all 19 archetypes and business metrics")
        print("   2. ✅ Performance Evaluation Tab - Upload CSV for analysis")
        print("   3. ✅ Employee Details Tab - See individual employee breakdown:")
        print("      • Who got promoted (with names and details)")
        print("      • Who received bonuses (with names and details)")
        print("      • Who was demoted (with names and details)")
        print("      • Search and filter all employees")
        print("   4. ✅ VaDE Insights Tab - Deep learning model information")
        print("\\n📊 INDIVIDUAL EMPLOYEE FEATURES:")
        print("   - Complete list of promoted employees with performance data")
        print("   - Complete list of bonus recipients with salary information")
        print("   - Complete list of demoted employees with reasons")
        print("   - Searchable database of ALL employees")
        print("   - Filter by department, promotion status, bonus status")
        print("   - Employee archetype classification for each individual")
        print("=" * 80)
        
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
        print("\\n👋 Employee details dashboard stopped by user")
        return True
    except Exception as e:
        print(f"\\n❌ Error launching employee details dashboard: {e}")
        print("💡 Try running manually:")
        print(f"   cd dashboard && python -m http.server {port}")
        print(f"   Then open: http://localhost:{port}/fixed_clean_dashboard.html")
        return False
    
    return True

def main():
    """Main function"""
    success = launch_employee_details_dashboard()
    
    if success:
        print("\\n✅ Employee details dashboard session completed successfully!")
        print("👥 Individual employee breakdown with promotion/bonus/demotion details!")
        print("\\n💼 PERFECT FOR HR AND MANAGEMENT:")
        print("   - See exactly who gets promoted, bonuses, or demoted")
        print("   - Individual employee records with complete details")
        print("   - Search and filter capabilities for easy navigation")
        print("   - Employee archetype classification for each person")
        print("   - Performance and salary information for decision making")
        print("   - Professional presentation ready for HR review")
        print("\\n🏆 COMPLETE INDIVIDUAL EMPLOYEE ANALYTICS DELIVERED!")
    else:
        print("\\n❌ Employee details dashboard launch failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()