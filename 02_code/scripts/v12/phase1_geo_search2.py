import urllib.request, urllib.parse, xml.etree.ElementTree as ET, time
def esearch(term, retmax=500):
    url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"+urllib.parse.urlencode(dict(db="gds",term=term,retmax=retmax,retmode="xml"))
    with urllib.request.urlopen(url, timeout=60) as f: root=ET.fromstring(f.read())
    return [e.text for e in root.findall(".//IdList/Id")]
def esummary(ids):
    out=[]
    for i in range(0,len(ids),200):
        url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"+urllib.parse.urlencode(dict(db="gds",id=",".join(ids[i:i+200]),retmode="xml"))
        with urllib.request.urlopen(url, timeout=60) as f: root=ET.fromstring(f.read())
        for doc in root.findall(".//DocSum"):
            d={}
            for it in doc.findall("Item"):
                n=it.attrib.get("Name")
                if n in ("title","gse","taxon","gdsType","n_samples","summary","Accession"): d[n]=it.text
            out.append(d)
    return out
terms=[
 "CD4 AND T cells AND age AND Homo sapiens[Organism] AND gse[ETYP]",
 "CD4-positive AND age AND Homo sapiens[Organism] AND gse[ETYP]",
 "CD4 T cell AND aging AND Homo sapiens[Organism] AND gse[ETYP]",
 "naive CD4 AND age AND Homo sapiens[Organism] AND gse[ETYP]",
 "CD4 AND healthy donors AND age AND Homo sapiens[Organism] AND gse[ETYP]",
]
allids=[]
for t in terms:
    ids=esearch(t); print("TERM",t,len(ids),flush=True); allids+=ids; time.sleep(0.4)
allids=list(dict.fromkeys(allids)); print("unique",len(allids),flush=True)
res=esummary(allids)
for d in sorted(res,key=lambda x:int(x.get("n_samples") or 0),reverse=True):
    try: ns=int(d.get("n_samples") or 0)
    except: ns=0
    if ns<25: continue
    title=(d.get("title") or "").replace("\n"," ")
    summ=(d.get("summary") or "").replace("\n"," ")
    txt=(title+" "+summ).lower()
    if ("cd4" in txt or "t-cell" in txt or "t cell" in txt) and ("age" in txt or "aging" in txt or "ageing" in txt):
        acc=d.get("Accession"); print(acc, ns, title[:180], "||", summ[:220], sep="\t")
