import os, re, uuid
from pathlib import Path
import fitz
from pptx import Presentation
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from openai import OpenAI

app=FastAPI()
QDRANT_URL=os.getenv("QDRANT_URL","http://localhost:6333")
COLLECTION="studymind_chunks"
model=SentenceTransformer(os.getenv("EMBEDDING_MODEL","sentence-transformers/all-MiniLM-L6-v2"))
qdrant=QdrantClient(url=QDRANT_URL)
llm=OpenAI(api_key=os.getenv("OPENAI_API_KEY"),base_url=os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1"))

def ensure_collection():
    try:
        qdrant.get_collection(COLLECTION)
    except Exception:
        qdrant.create_collection(COLLECTION,vectors_config=models.VectorParams(size=model.get_sentence_embedding_dimension(),distance=models.Distance.COSINE))

@app.on_event("startup")
def startup():
    ensure_collection()

def extract(path,name):
    ext=Path(name).suffix.lower()
    pages=[]
    if ext==".pdf":
        doc=fitz.open(path)
        for i,p in enumerate(doc):
            text=p.get_text("text").strip()
            if text: pages.append((i+1,text))
    elif ext==".pptx":
        prs=Presentation(path)
        for i,slide in enumerate(prs.slides):
            text="\n".join(s.text for sh in slide.shapes if hasattr(sh,"text") for s in [sh]).strip()
            if text: pages.append((i+1,text))
    else:
        text=Path(path).read_text(errors="ignore").strip()
        if text: pages.append((1,text))
    return pages

def chunks(text,size=900,overlap=150):
    words=text.split()
    out=[]
    start=0
    while start<len(words):
        end=min(len(words),start+size)
        out.append(" ".join(words[start:end]))
        if end==len(words): break
        start=end-overlap
    return out

def generate(system,user):
    if not os.getenv("OPENAI_API_KEY"): raise HTTPException(500,"OPENAI_API_KEY is not configured")
    r=llm.chat.completions.create(model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),messages=[{"role":"system","content":system},{"role":"user","content":user}],temperature=0.2)
    return r.choices[0].message.content

@app.post("/ingest")
async def ingest(file:UploadFile=File(...),student_id:str=Form(...),subject_id:str=Form(...),subject_name:str=Form(...),document_id:str=Form(...),document_name:str=Form(...)):
    data=await file.read()
    temp=f"/tmp/{uuid.uuid4()}_{document_name.replace('/','_')}"
    Path(temp).write_bytes(data)
    pages=extract(temp,document_name)
    Path(temp).unlink(missing_ok=True)
    if not pages: raise HTTPException(400,"No readable text found")
    points=[]
    for page,text in pages:
        for idx,chunk in enumerate(chunks(text)):
            vec=model.encode(chunk,normalize_embeddings=True).tolist()
            points.append(models.PointStruct(id=str(uuid.uuid4()),vector=vec,payload={"student_id":student_id,"subject_id":subject_id,"subject_name":subject_name,"document_id":document_id,"document_name":document_name,"page":page,"chunk":idx,"text":chunk}))
    qdrant.upsert(COLLECTION,points=points,wait=True)
    return {"pages":len(pages),"chunks":len(points)}

class Query(BaseModel):
    student_id:str
    subject_id:str
    question:str
    limit:int=6

@app.post("/query")
def query(q:Query):
    vec=model.encode(q.question,normalize_embeddings=True).tolist()
    result=qdrant.query_points(collection_name=COLLECTION,query=vec,query_filter=models.Filter(must=[models.FieldCondition(key="student_id",match=models.MatchValue(value=q.student_id)),models.FieldCondition(key="subject_id",match=models.MatchValue(value=q.subject_id))]),limit=q.limit,with_payload=True).points
    if not result: return {"answer":"I could not find relevant information in this subject's uploaded notes.","sources":[]}
    context=[]
    sources=[]
    for i,r in enumerate(result,1):
        p=r.payload
        context.append(f"[{i}] {p['document_name']} page {p['page']}\n{p['text']}")
        sources.append({"document":p["document_name"],"page":p["page"],"score":round(float(r.score),4)})
    system="Answer only from the supplied student notes. If the notes do not contain enough information, say so. Do not use outside facts. Give a clear student-friendly answer and refer to sources as [1], [2] when useful."
    answer=generate(system,f"Context:\n\n{chr(10).join(context)}\n\nQuestion: {q.question}")
    return {"answer":answer,"sources":sources}

class Generate(BaseModel):
    student_id:str
    subject_id:str
    topic:str=""
    instruction:str
    limit:int=8

@app.post("/generate")
def generate_content(g:Generate):
    vec=model.encode(g.topic or g.instruction,normalize_embeddings=True).tolist()
    result=qdrant.query_points(collection_name=COLLECTION,query=vec,query_filter=models.Filter(must=[models.FieldCondition(key="student_id",match=models.MatchValue(value=g.student_id)),models.FieldCondition(key="subject_id",match=models.MatchValue(value=g.subject_id))]),limit=g.limit,with_payload=True).points
    context="\n\n".join(f"{p.payload['document_name']} page {p.payload['page']}: {p.payload['text']}" for p in result)
    system="Use only the supplied student notes. Produce the requested study material accurately. Do not invent facts absent from the notes."
    answer=generate(system,f"Notes:\n{context}\n\nRequest: {g.instruction}")
    return {"content":answer,"sources":[{"document":r.payload["document_name"],"page":r.payload["page"]} for r in result]}
