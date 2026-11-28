@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo  === Analista de futbol: actualizando ligas y prode ===
echo.
set PY=python
where py >nul 2>nul && set PY=py
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto sinpython
if exist ".instalado" goto descargar
echo  Instalando librerias, solo la primera vez. Tarda unos minutos...
%PY% -m pip install -r requirements-ligas.txt
if errorlevel 1 goto fallo
echo ok> .instalado
:descargar
echo  Bajando resultados, cuotas y proximos partidos...
%PY% scripts\04_ligas.py
if errorlevel 1 goto fallo
%PY% scripts\05_exportar_html.py
if errorlevel 1 goto fallo
echo.
echo  Listo. Abriendo dashboard.html...
start "" "dashboard.html"
timeout /t 3 >nul
exit /b 0
:sinpython
echo  No encontre Python 3.10 o mas nuevo.
echo  Instalalo desde https://www.python.org/downloads/
echo  IMPORTANTE: en el instalador tilda "Add python.exe to PATH".
echo  Despues cerra esta ventana y volve a hacer doble clic en actualizar.bat
pause
exit /b 1
:fallo
echo.
echo  Algo fallo. Revisa el mensaje de arriba o el archivo data\errores_extraccion.log
pause
exit /b 1
