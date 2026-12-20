import os
import uvicorn

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"Starting Idhar Se Kidhar at http://{host}:{port}")
    uvicorn.run("server:app", host=host, port=port, reload=True)