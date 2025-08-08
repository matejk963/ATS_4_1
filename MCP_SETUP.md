# MCP Server Configuration for ATS_4

## Overview
Model Context Protocol (MCP) servers provide enhanced capabilities for database operations and file system access. This setup includes two specialized servers optimized for the ATS_4 energy trading system.

## ✅ Configured MCP Servers

### 1. Energy Trading Database Server
- **Purpose**: Provides secure database access to energy trading databases
- **Command**: `/home/krajcovic/miniconda3/envs/ATS_4/bin/python /mnt/c/Users/krajcovic/Documents/GitHub/MCP_servers/mcp/mcp-server-lite.py`
- **Status**: ✅ **READY** - All dependencies installed and tested
- **Features**:
  - TimescaleDB and PostgreSQL operations
  - Energy market data queries
  - Query performance analysis
  - Database metadata inspection
  - Secure credential management

### 2. Filesystem Server
- **Purpose**: Provides secure file system access for the ATS_4 project
- **Command**: `npx @modelcontextprotocol/server-filesystem /mnt/c/Users/krajcovic/Documents/GitHub/ATS_4`
- **Status**: ✅ **READY** - Package installed and tested
- **Features**:
  - Secure file read/write operations
  - Directory listing and navigation
  - File search and manipulation
  - Project structure access

## 🛠️ Installation Summary

### Dependencies Installed
✅ **Python Dependencies** (in ATS_4 conda environment):
- `python-dotenv` - Environment variable management
- `psycopg2-binary` - PostgreSQL database adapter
- `sqlalchemy` - Database ORM
- `fastmcp` - MCP server framework
- `psutil` - System monitoring

✅ **Node.js Dependencies**:
- `@modelcontextprotocol/server-filesystem` - Filesystem MCP server
- Node.js v18.19.1 (compatible with package requirements)

### Environment Setup
- ✅ Conda environment `ATS_4` activated and functional
- ✅ Python 3.11.13 verified
- ✅ Node.js and npm verified
- ✅ Project structure validated

## 🧪 Validation

### Automated Testing
Run the validation script to verify all MCP servers:
```bash
pwsh -Command "/home/krajcovic/miniconda3/envs/ATS_4/bin/python /mnt/c/Users/krajcovic/Documents/GitHub/ATS_4/mcp_validation.py"
```

**Latest Test Results**: ✅ All 4/4 tests passed
- Environment Setup: ✅ PASS
- Project Structure: ✅ PASS
- Database MCP Server: ✅ PASS
- Filesystem MCP Server: ✅ PASS

### Manual Testing
Test individual servers manually:

**Database Server:**
```bash
pwsh -Command "/home/krajcovic/miniconda3/envs/ATS_4/bin/python /mnt/c/Users/krajcovic/Documents/GitHub/MCP_servers/mcp/mcp-server-lite.py --help"
```

**Filesystem Server:**
```bash
pwsh -Command "npx @modelcontextprotocol/server-filesystem /mnt/c/Users/krajcovic/Documents/GitHub/ATS_4"
```

## 🚀 Usage

### In Claude Code
Once MCP servers are connected in Claude Code, you'll have access to:

**Database Operations:**
- Query energy trading databases directly
- Access TimescaleDB time-series data
- Analyze market data with SQL
- Monitor database performance

**File System Operations:**
- Read and modify project files
- Navigate project structure
- Search code and documentation
- Manage configuration files

### Configuration Commands
The exact commands for Claude Code MCP configuration:

1. **Database Server**: `/home/krajcovic/miniconda3/envs/ATS_4/bin/python /mnt/c/Users/krajcovic/Documents/GitHub/MCP_servers/mcp/mcp-server-lite.py`

2. **Filesystem Server**: `npx @modelcontextprotocol/server-filesystem /mnt/c/Users/krajcovic/Documents/GitHub/ATS_4`

## 🔧 Troubleshooting

### Common Issues
1. **Database connection fails**: Verify database credentials in environment variables
2. **Filesystem access denied**: Check file permissions for project directory
3. **Node.js version issues**: Current setup uses Node.js v18.19.1 (compatible)
4. **Python import errors**: Ensure ATS_4 conda environment is activated

### Validation Script
If any issues arise, run the validation script for detailed diagnostics:
```bash
python mcp_validation.py
```

### Support
For MCP-related issues:
- Check logs in the validation script output
- Verify environment activation
- Test individual server components
- Review project file permissions

## 📝 Notes
- Both servers are configured for the WSL2 environment
- Database server includes intelligent routing between TimescaleDB and PostgreSQL
- Filesystem server is restricted to the ATS_4 project directory for security
- All dependencies are installed in the ATS_4 conda environment