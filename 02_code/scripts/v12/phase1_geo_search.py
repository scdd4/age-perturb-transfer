#!/usr/bin/env python3
"""Search GEO for human CD4 T-cell aging expression datasets."""
import urllib.request, urllib.parse, xml.etree.ElementTree as ET, time, sys
def esearch(term, retmax=200):
    url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"+urllib.parse.urlencode(dict(db="gds",term=term,retmax=retmax,retmode="xml"))
    with urllib.request.urlopen(url, timeout=60) as f:
        root=ET.fromstring(f.read())
    return [e.text for e in root.findall(".//IdList/Id")]
def esummary(ids):
    out=[]
    for i in range(0,len(ids),100):
        chunk=ids[i:i+100]
        url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"+urllib.parse.urlencode(dict(db="gds",id=",".join(chunk),retmode="xml"))
        with urllib.request.urlopen(url, timeout=60) as f:
            root=ET.fromstring(f.read())
        for doc in root.findall(".//DocSum"):
            d={}
            for it in doc.findall("Item"):
                name=it.attrib.get("Name")
                if name in ("title","gse","taxon","gdsType","n_samples","summary","PDAT","Accession"):
                    d[name]=it.text
            out.append(d)
    return out
terms=[
 'CD4 AND (aging OR ageing OR age) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[DataSet Type]',
 'CD4 AND (aging OR ageing OR age) AND "Homo sapiens"[Organism] AND "Expression profiling by array"[DataSet Type]',
 '"CD4-positive" AND (aging OR ageing OR age) AND "Homo sapiens"[Organism]',
 '("T cell" OR "T-cell") AND (aging OR ageing) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[DataSet Type]',
 '("T cell" OR "T-cell") AND (aging OR ageing) AND "Homo sapiens"[Organism] AND "Expression profiling by array"[DataSet Type]',
]
allids=[]
for t in terms:
    ids=esearch(t, 200)
    print("TERM",t,"->",len(ids), flush=True)
    allids += ids
    time.sleep(0.4)
allids=list(dict.fromkeys(allids))
print("unique",len(allids), flush=True)
res=esummary(allids)
for d in sorted(res, key=lambda x: int(x.get("n_samples") or 0), reverse=True):
    title=(d.get("title") or "").replace("\n"," ")
    if any(k in title.lower() for k in ["cd4","t cell","t-cell","tcell","pbmc","immune","lymph","aging","ageing","age"]):
        print(f'{d.get("Accession")}\t{d.get("n_samples")}\t{title}\t{(d.get("summary") or "")[:200].replace(chr(10)," ")}')
