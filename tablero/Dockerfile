FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir --upgrade pip==26.3 \
    && python -m pip install --no-cache-dir streamlit==1.58.0 requests==2.34.2
COPY tablero.py .
ENV HOME=/tmp
USER 10001:10001
CMD ["streamlit", "run", "tablero.py", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
