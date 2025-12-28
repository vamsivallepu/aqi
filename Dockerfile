FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt
# RUN npm -i

COPY app/ app/

# COPY randomforrest_model/ app/randomforrest_model/
COPY randomforrest_model/ randomforrest_model/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]