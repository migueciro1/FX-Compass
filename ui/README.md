# Interfaz gráfica local

La interfaz se implementa en `../app.py` con Streamlit y Plotly. Los flujos de integración se encuentran en `workflows.py` y las exportaciones descargables en `exporters.py`.

La aplicación se ejecuta en loopback (`127.0.0.1:8501`) y no realiza solicitudes de red. Instala las dependencias una vez con `../instalar_dependencias.bat` o `../instalar_dependencias.sh`; después puede utilizarse sin conexión.

Ver `../docs/etapa6.md` y `../docs/manual_usuario_etapa6.md` para arquitectura, validación y uso.
