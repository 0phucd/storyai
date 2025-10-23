import asyncio
import json
from mcp_timeline_integration import AgentBasedMCPTimelineIntegration

async def check_tools():
    """Kiểm tra schema của các MCP tools"""
    integration = AgentBasedMCPTimelineIntegration()
    await integration.mcp_client.connect()
    
    print("=== MCP TOOLS FROM SERVER ===")
    
    # Lấy tools trực tiếp từ MCP server
    tools_response = await integration.mcp_client.session.list_tools()
    mcp_tools = tools_response.tools if hasattr(tools_response, 'tools') else []
    
    for tool in mcp_tools:
        print(f"\nTool: {tool.name}")
        print(f"Description: {tool.description}")
        
        # Kiểm tra inputSchema thực tế từ MCP server
        if hasattr(tool, 'inputSchema') and tool.inputSchema:
            print(f"Input Schema type: {type(tool.inputSchema)}")
            print(f"Input Schema content: {json.dumps(tool.inputSchema, indent=2, ensure_ascii=False)}")
            
            if hasattr(tool.inputSchema, 'properties'):
                print("Properties:")
                for prop_name, prop_def in tool.inputSchema.properties.items():
                    print(f"  - {prop_name}: {getattr(prop_def, 'type', 'unknown')}")
                    if hasattr(prop_def, 'description'):
                        print(f"    Description: {prop_def.description}")
            
            if hasattr(tool.inputSchema, 'required'):
                print(f"Required fields: {tool.inputSchema.required}")
        else:
            print("No input schema")
    
    await integration.mcp_client.disconnect()

if __name__ == "__main__":
    asyncio.run(check_tools()) 