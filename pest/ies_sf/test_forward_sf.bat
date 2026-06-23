@echo off
cd /d %~dp0
python model_forward.py
type model_outputs.dat
