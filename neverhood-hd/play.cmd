@echo off
rem Usage: play.cmd "folder with the .blb files"   The folder is remembered.
setlocal
set "HERE=%~dp0"
if not "%~1"=="" >"%HERE%game-path.txt" echo %~1
if exist "%HERE%game-path.txt" set /p GAME=<"%HERE%game-path.txt"
if not defined GAME set /p "GAME=Folder with your copy of The Neverhood: "
if exist "%GAME%\i.blb" goto found
echo Could not find i.blb in "%GAME%".
if exist "%HERE%game-path.txt" del "%HERE%game-path.txt"
pause
exit /b 1
:found
>"%HERE%game-path.txt" echo %GAME%
if not exist "%HERE%saves" mkdir "%HERE%saves"
set "INI=%HERE%hd.ini"
>"%INI%" echo [scummvm]
>>"%INI%" echo gui_theme=builtin
>>"%INI%" echo [neverhood]
>>"%INI%" echo gameid=neverhood
>>"%INI%" echo engineid=neverhood
>>"%INI%" echo platform=windows
>>"%INI%" echo language=en
>>"%INI%" echo path=%GAME%
>>"%INI%" echo extrapath=%HERE%..\dists\engine-data
>>"%INI%" echo hd_art=%HERE%hd
>>"%INI%" echo savepath=%HERE%saves
"%HERE%..\scummvm.exe" -c "%INI%" neverhood >"%HERE%log.txt" 2>&1
