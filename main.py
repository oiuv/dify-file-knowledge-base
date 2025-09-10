import os
import sqlite3
import json
import faiss
import numpy as np
import dashscope
from http import HTTPStatus
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from openai import OpenAI
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()
DATA_DIR = "data"

# --- API Clients ---
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# --- Dify API Models ---
class RetrievalSetting(BaseModel):
    top_k: int
    score_threshold: float

class Condition(BaseModel):
    name: List[str]
    comparison_operator: str
    value: Optional[str] = None

class MetadataCondition(BaseModel):
    logical_operator: Optional[str] = 'and'
    conditions: List[Condition]

class RetrievalRequest(BaseModel):
    knowledge_id: str
    query: str
    retrieval_setting: RetrievalSetting
    metadata_condition: Optional[MetadataCondition] = None

class Record(BaseModel):
    content: str
    score: float
    title: str
    metadata: Dict[str, Any]

class RetrievalResponse(BaseModel):
    records: List[Record]

class ErrorResponse(BaseModel):
    error_code: int
    error_msg: str

# --- FastAPI App ---
app = FastAPI()

# --- API Key Authentication ---
API_KEY = os.getenv("DIFY_API_KEY", "your_dify_secret_key")

@app.middleware("http")
async def verify_api_key(request: Request, call_next):
    if request.url.path == "/retrieval":
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error_code": 1001, "error_msg": "Authorization header is missing."}
            )
        
        parts = auth_header.split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error_code": 1001, "error_msg": "Invalid Authorization header format. Expected format is 'Bearer <api-key>'."}
            )
        
        token = parts[1]
        if token != API_KEY:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"error_code": 1002, "error_msg": "Authorization failed."}
            )
            
    response = await call_next(request)
    return response


@app.post("/retrieval", response_model=RetrievalResponse, responses={404: {"model": ErrorResponse}})
async def retrieval(request: RetrievalRequest):
    """Handles the knowledge base retrieval request from Dify."""
    knowledge_id = request.knowledge_id
    
    db_path = os.path.join(DATA_DIR, f"{knowledge_id}_meta.db")
    index_path = os.path.join(DATA_DIR, f"{knowledge_id}_index.faiss")

    if not os.path.exists(db_path) or not os.path.exists(index_path):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error_code": 2001, "error_msg": f"Knowledge base '{knowledge_id}' does not exist or is not indexed."}
        )

    try:
        index = faiss.read_index(index_path)
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load knowledge base artifacts: {e}")

    queries = [request.query]
    try:
        print(f"Original query: {request.query}")
        system_prompt = """You are a query expansion assistant. Based on the user query, generate 3 alternative, keyword-focused search queries for a technical programming language knowledge base. Return a JSON list of strings. For example, for the query 'how to use create apply', you could generate [\"LPC apply create function\", \"documentation for apply create\", \"create apply\"]"""
        completion = client.chat.completions.create(
            model="qwen-flash",
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': request.query}
            ]
        )
        expanded_queries_str = completion.choices[0].message.content
        expanded_queries = json.loads(expanded_queries_str)
        queries.extend(expanded_queries)
        print(f"Expanded queries: {queries}")
    except Exception as e:
        print(f"Query expansion failed, using original query only. Error: {e}")

    all_results = {}
    for q in queries:
        try:
            response = client.embeddings.create(model="text-embedding-v4", input=q)
            query_vector = np.array([response.data[0].embedding], dtype='float32')
            k = 20 # Recall more documents for re-ranking
            distances, indices = index.search(query_vector, k)
            max_dist = np.max(distances[0]) if len(distances[0]) > 0 and np.max(distances[0]) > 0 else 1.0
            for i, idx in enumerate(indices[0]):
                dist = distances[0][i]
                score = max(0, 1 - (dist / (max_dist * 1.5)))
                chunk_id = int(idx) + 1
                if chunk_id not in all_results or score > all_results[chunk_id]:
                    all_results[chunk_id] = score
        except Exception as e:
            print(f"Error during vector search for query '{q}': {e}")
            continue

    sorted_results = sorted(all_results.items(), key=lambda item: item[1], reverse=True)
    
    candidate_ids = [item[0] for item in sorted_results[:20]]
    if not candidate_ids:
        conn.close()
        return RetrievalResponse(records=[])

    placeholders = ', '.join('?' for _ in candidate_ids)
    cursor.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", tuple(candidate_ids))
    candidate_rows = cursor.fetchall()
    candidate_map = {row['chunk_id']: row for row in candidate_rows}
    ordered_candidates = [candidate_map[cid] for cid in candidate_ids if cid in candidate_map]

    print("\n--- Re-ranking with gte-rerank-v2 model ---")
    doc_texts_for_rerank = [row['chunk_text'] for row in ordered_candidates]
    
    try:
        rerank_resp = dashscope.TextReRank.call(
            model="gte-rerank-v2",
            query=request.query,
            documents=doc_texts_for_rerank,
            top_n=request.retrieval_setting.top_k,
            return_documents=False # We only need the order, not the content
        )
    except Exception as e:
        conn.close()
        raise HTTPException(status_code=500, detail=f"Re-rank API call failed: {e}")

    records = []
    if rerank_resp.status_code == HTTPStatus.OK:
        score_threshold = request.retrieval_setting.score_threshold
        print(f"\n--- Final Results (Re-ranked, Threshold: {score_threshold}) ---")
        for result in rerank_resp.output.results:
            original_doc_info = ordered_candidates[result.index]
            chunk_id = original_doc_info['chunk_id']
            original_score = all_results[chunk_id]
            
            print(f"  -> Original Score: {original_score:.4f}, Re-ranker Pos: {result.index}, Doc: '{original_doc_info['chunk_text'][:70]}...'\n")

            if original_score >= score_threshold:
                metadata = json.loads(original_doc_info['metadata_json'])
                records.append(
                    Record(
                        content=original_doc_info['chunk_text'],
                        score=original_score, # Use our own reliable score
                        title=metadata.get('topic', os.path.basename(original_doc_info['file_path'])) ,
                        metadata=metadata
                    )
                )
        print(f"Process complete. Returning {len(records)} records.")
    else:
        print(f"Re-rank API call failed with code: {rerank_resp.code}, message: {rerank_resp.message}")

    conn.close()
    return RetrievalResponse(records=records)


if __name__ == "__main__":
    import uvicorn
    print("Starting API server...")
    print(f"To test, send a POST request to http://127.0.0.1:8080/retrieval")
    uvicorn.run(app, host="0.0.0.0", port=8080)
