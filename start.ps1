$env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"
$env:TF_ENABLE_ONEDNN_OPTS = "0"
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
