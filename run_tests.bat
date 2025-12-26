@echo off
python -m pytest test_agent_tools_hook_origin.py test_agent_tools_hook.py -v
if %errorlevel% neq 0 exit /b %errorlevel%