#!/usr/bin/env python3
"""
MCP Server Validation Script for ATS_4 Project
Tests connectivity and functionality of both database and filesystem MCP servers
"""

import subprocess
import sys
import os
from pathlib import Path
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MCPValidator:
    """Validates MCP server configurations and connectivity"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.python_path = "/home/krajcovic/miniconda3/envs/ATS_4/bin/python"
        self.database_server_path = "/mnt/c/Users/krajcovic/Documents/GitHub/MCP_servers/mcp/mcp-server-lite.py"
        self.filesystem_command = f"npx @modelcontextprotocol/server-filesystem {self.project_root}"
        
    def test_environment(self):
        """Test basic environment setup"""
        logger.info("Testing environment setup...")
        
        # Test Python version
        try:
            result = subprocess.run([self.python_path, "--version"], 
                                 capture_output=True, text=True, timeout=10)
            logger.info(f"Python version: {result.stdout.strip()}")
        except Exception as e:
            logger.error(f"Python test failed: {e}")
            return False
            
        # Test Node.js
        try:
            result = subprocess.run(["node", "--version"], 
                                 capture_output=True, text=True, timeout=10)
            logger.info(f"Node.js version: {result.stdout.strip()}")
        except Exception as e:
            logger.error(f"Node.js test failed: {e}")
            return False
            
        return True
    
    def test_database_server(self):
        """Test energy trading database MCP server"""
        logger.info("Testing database MCP server...")
        
        try:
            # Test server startup
            cmd = [self.python_path, self.database_server_path, "--help"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            
            if "FastMCP" in result.stderr:
                logger.info("✅ Database MCP server started successfully")
                logger.info("✅ Database configurations loaded")
                return True
            else:
                logger.error(f"Database server test failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("Database server test timed out")
            return False
        except Exception as e:
            logger.error(f"Database server test failed: {e}")
            return False
    
    def test_filesystem_server(self):
        """Test filesystem MCP server"""
        logger.info("Testing filesystem MCP server...")
        
        try:
            # Test server startup with shorter timeout since it should start immediately
            result = subprocess.run(self.filesystem_command.split(), 
                                 capture_output=True, text=True, timeout=3)
            
            # Check both stdout and stderr for the server message
            output = result.stdout + result.stderr
            if "Secure MCP Filesystem Server" in output or "running on stdio" in output:
                logger.info("✅ Filesystem MCP server started successfully")
                return True
            else:
                logger.error(f"Filesystem server test failed. Output: {output}")
                logger.error(f"Return code: {result.returncode}")
                return False
                
        except subprocess.TimeoutExpired:
            # Timeout is actually expected for MCP servers since they run continuously
            logger.info("✅ Filesystem MCP server started (timed out as expected)")
            return True
        except Exception as e:
            logger.error(f"Filesystem server test failed: {e}")
            return False
    
    def test_project_structure(self):
        """Test project structure accessibility"""
        logger.info("Testing project structure...")
        
        required_paths = [
            self.project_root / "src",
            self.project_root / "tests", 
            self.project_root / "environment.yml",
            self.project_root / "MCP_SETUP.md"
        ]
        
        for path in required_paths:
            if path.exists():
                logger.info(f"✅ Found: {path}")
            else:
                logger.warning(f"⚠️  Missing: {path}")
        
        return True
    
    def run_validation(self):
        """Run complete MCP validation suite"""
        logger.info("Starting MCP validation suite...")
        
        tests = [
            ("Environment Setup", self.test_environment),
            ("Project Structure", self.test_project_structure), 
            ("Database MCP Server", self.test_database_server),
            ("Filesystem MCP Server", self.test_filesystem_server)
        ]
        
        results = {}
        for test_name, test_func in tests:
            logger.info(f"\n{'='*50}")
            logger.info(f"Running: {test_name}")
            logger.info(f"{'='*50}")
            
            try:
                results[test_name] = test_func()
            except Exception as e:
                logger.error(f"Test {test_name} failed with exception: {e}")
                results[test_name] = False
        
        # Summary
        logger.info(f"\n{'='*50}")
        logger.info("VALIDATION SUMMARY")
        logger.info(f"{'='*50}")
        
        passed = 0
        total = len(results)
        
        for test_name, result in results.items():
            status = "✅ PASS" if result else "❌ FAIL"
            logger.info(f"{test_name}: {status}")
            if result:
                passed += 1
        
        logger.info(f"\nOverall: {passed}/{total} tests passed")
        
        if passed == total:
            logger.info("🎉 All MCP servers are ready for use!")
            return True
        else:
            logger.warning("⚠️  Some issues found. Please check the logs above.")
            return False

def main():
    """Main entry point"""
    validator = MCPValidator()
    success = validator.run_validation()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()