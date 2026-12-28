FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG GLM_BUILD_REVISION=unknown
ENV GLM_BUILD_REVISION=${GLM_BUILD_REVISION}
COPY server.py .
COPY glmstudio ./glmstudio
COPY static ./static

ENV HOST=0.0.0.0 PORT=8000 DATA_DIR=/app/data
VOLUME ["/app/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)" || exit 1

CMD ["python", "server.py"]
