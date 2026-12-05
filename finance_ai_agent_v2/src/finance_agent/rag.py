"""PDF retrieval with explicit filename and page provenance."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

@dataclass
class Chunk:
    text: str
    source: str
    page: int

class ReportIndex:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name=model_name
        self._model=None
        self.chunks=[]
        self.vectors=None

    def __deepcopy__(self, memo):
        # Gradio State deep-copies values between events. The index is treated as
        # immutable after construction, so share it instead of duplicating the
        # SentenceTransformer model and embedding matrix on every interaction.
        return self

    @property
    def model(self):
        if self._model is None:
            self._model=SentenceTransformer(self.model_name)
        return self._model

    @staticmethod
    def split(text, size=1100, overlap=180):
        text=" ".join(text.split())
        pieces=[]
        start=0
        while start<len(text):
            end=min(start+size,len(text))
            if end<len(text):
                boundary=text.rfind(" ",start+size//2,end)
                if boundary>start: end=boundary
            pieces.append(text[start:end])
            if end==len(text): break
            start=max(end-overlap,start+1)
        return pieces

    def add_pdf(self, path):
        file=Path(path)
        new=[]
        for page_no,page in enumerate(PdfReader(str(file)).pages,1):
            for text in self.split(page.extract_text() or ""):
                if text.strip(): new.append(Chunk(text,file.name,page_no))
        if not new:
            raise ValueError("PDF 沒有可擷取的文字；掃描檔請先 OCR。")
        vectors=np.asarray(self.model.encode([x.text for x in new],normalize_embeddings=True),dtype=np.float32)
        self.chunks.extend(new)
        self.vectors=vectors if self.vectors is None else np.vstack([self.vectors,vectors])
        return len(new)

    def search(self, query, top_k=5):
        if self.vectors is None: return []
        q=np.asarray(self.model.encode([query],normalize_embeddings=True)[0],dtype=np.float32)
        scores=self.vectors@q
        ids=np.argsort(scores)[::-1][:top_k]
        return [{"text":self.chunks[i].text,"source":self.chunks[i].source,
                 "page":self.chunks[i].page,"similarity":round(float(scores[i]),4)} for i in ids]
