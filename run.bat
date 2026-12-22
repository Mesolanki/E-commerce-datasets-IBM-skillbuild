@echo off
title SkillBuild AI/ML Dataset Studio
cd /d "%~dp0"
echo Starting SkillBuild AI/ML Dataset Studio...
echo Open http://127.0.0.1:8000 in your browser.
start "" http://127.0.0.1:8000
python app.py
pause

