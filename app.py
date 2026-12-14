import os, hashlib
from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from neo4j import GraphDatabase
from pyvis.network import Network

load_dotenv()

st.set_page_config(page_title="ICMR STW Clinical Knowledge Graph Q&A", layout="wide")

@st.cache_resource
def init_resources():
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"].strip(),
        auth=(os.environ["NEO4J_USERNAME"].strip(), os.environ["NEO4J_PASSWORD"].strip())
    )
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    return driver, client

driver, client = init_resources()

def local_768_vec(text: str) -> list[float]:
    vec = [0.0] * 768
    tokens = text.lower().split()
    if not tokens:
        vec[0] = 1.0
        return vec
    for i, tok in enumerate(tokens):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % 768] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
        if i + 1 < len(tokens):
            bi = f"{tok}_{tokens[i+1]}"
            hb = int(hashlib.md5(bi.encode("utf-8")).hexdigest(), 16)
            vec[hb % 768] += 0.5 * (1.0 if ((hb >> 8) & 1) == 0 else -1.0)
    norm = sum(x * x for x in vec) ** 0.5
    if norm > 0:
        vec = [x / norm for x in vec]
    else:
        vec[0] = 1.0
    return vec

def get_query_vector(question: str):
    try:
        emb = client.models.embed_content(
            model="gemini-embedding-001",
            contents=question,
            config=types.EmbedContentConfig(output_dimensionality=768)
        )
        return emb.embeddings[0].values, False
    except Exception as e:
        if "429" in str(e):
            return local_768_vec(question), True
        raise

with st.sidebar:
    st.title("ICMR STW Graph Engine")
    with driver.session() as session:
        total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        total_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        stats = session.run("MATCH (n) RETURN labels(n)[0] AS Label, count(n) AS Count ORDER BY Count DESC").data()

    st.metric("Total Knowledge Graph Nodes", f"{total_nodes:,}", delta="Target: >14,000")
    st.metric("Total Clinical Relationships", f"{total_rels:,}")
    st.divider()
    st.subheader("Ontology Breakdown")
    for s in stats:
        st.write(f"**{s['Label']}**: {s['Count']:,}")

    st.divider()
    care_level = st.selectbox(
        "Healthcare Facility Tier (ICMR Filter)",
        ["All Levels", "Primary", "Secondary", "Tertiary"]
    )

def retrieve_subgraph(question: str, care_filter: str):
    q_vec, used_fallback = get_query_vector(question)

    cypher = """
    CALL db.index.vector.queryNodes('decision_rule_vec', 8, $q_vec)
    YIELD node AS rule, score
    WHERE ($care = 'All Levels' OR toLower(rule.care_level) CONTAINS toLower($care))

    MATCH (rule)-[:PART_OF]->(g:Guideline)
    WITH g, collect({trigger: rule.trigger, action: rule.action, care: rule.care_level, score: round(score, 3)}) AS matched_rules, max(score) AS top_score
    ORDER BY top_score DESC LIMIT 2

    OPTIONAL MATCH (g)-[:HAS_REGIMEN]->(dr:DosageRegimen)-[:USES_DRUG]->(d:Drug)
      WHERE ($care = 'All Levels' OR toLower(dr.care_level) CONTAINS toLower($care))
    OPTIONAL MATCH (g)-[:REQUIRES_TEST]->(t:DiagnosticTest)
    OPTIONAL MATCH (g)-[:HAS_SYMPTOM]->(s:SymptomSign)
    OPTIONAL MATCH (g)-[:REFER_IF]->(rf:ReferralCriterion)

    RETURN g.title AS guideline,
           g.icd10 AS icd10,
           g.specialty AS specialty,
           matched_rules,
           collect(DISTINCT {drug: d.name, dose: dr.dose, freq: dr.frequency, dur: dr.duration, care: dr.care_level}) AS regimens,
           collect(DISTINCT t.name) AS tests,
           collect(DISTINCT s.name) AS symptoms,
           collect(DISTINCT rf.description) AS referrals
    """
    with driver.session() as session:
        return session.run(cypher, q_vec=q_vec, care=care_filter).data(), used_fallback

def build_pyvis_html(records):
    net = Network(height="420px", width="100%", bgcolor="#0e1117", font_color="white", directed=True)
    for rec in records:
        g_id = f"G_{rec['guideline']}"
        net.add_node(g_id, label=f"{rec['guideline']}\n({rec['icd10']})", color="#ff4b4b", size=28, shape="box")

        for reg in rec["regimens"][:8]:
            if reg["drug"]:
                d_id = f"D_{reg['drug']}"
                r_id = f"R_{reg['drug']}_{reg['dose']}"
                net.add_node(d_id, label=reg["drug"].title(), color="#00c0f2", size=20)
                net.add_node(r_id, label=f"{reg['dose']} | {reg['freq']}", color="#21c354", size=14)
                net.add_edge(g_id, r_id, label="HAS_REGIMEN")
                net.add_edge(r_id, d_id, label="USES_DRUG")

        for tst in rec["tests"][:6]:
            t_id = f"T_{tst}"
            net.add_node(t_id, label=tst, color="#ffa421", size=16)
            net.add_edge(g_id, t_id, label="REQUIRES_TEST")

        for ref in rec["referrals"][:4]:
            rf_id = f"RF_{ref[:25]}"
            net.add_node(rf_id, label=f"REFER: {ref[:35]}...", color="#ff2b2b", size=18)
            net.add_edge(g_id, rf_id, label="REFER_IF")

    net.repulsion(node_distance=160, spring_length=140)
    return net.generate_html()

st.header("ICMR Standard Treatment Workflows — Clinical Decision Q&A")
query = st.text_input(
    "Ask a clinical management, diagnostic, or drug dosage question:",
    placeholder="e.g., How should moderate acne unresponsive to topical therapy be managed at primary care?"
)

if st.button("Query Clinical Knowledge Graph", type="primary") and query:
    with st.spinner("Traversing ICMR Knowledge Graph..."):
        subgraph, used_fallback = retrieve_subgraph(query, care_level)

    if used_fallback:
        st.info("Embedding daily free-tier quota reached; using local 768-dim fallback vector for retrieval.")

    if not subgraph:
        st.warning("No matching ICMR Standard Treatment Workflow found. Try switching Facility Tier to 'All Levels'.")
    else:
        primary_stw = subgraph[0]

        if primary_stw["referrals"]:
            st.error(
                "**ICMR Red-Flag Referral Criteria:** " +
                " | ".join(primary_stw["referrals"][:4])
            )

        prompt = f"""
        Answer the clinical question strictly using ONLY the retrieved ICMR Standard Treatment Workflow subgraph below.
        - Open with the exact ICMR Guideline Title, Specialty, and ICD-10 Code.
        - Organize management by Care Level (Primary / Secondary / Tertiary) and list exact drug doses, frequencies, and durations.
        - Highlight diagnostic tests and referral triggers.
        - Do NOT invent any drug or dosage outside the provided JSON.

        Question: {query}
        Selected Facility Tier: {care_level}
        Retrieved Subgraph: {subgraph}
        """
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader(f"Guideline: {primary_stw['guideline']} ({primary_stw['icd10']})")
            st.markdown(response.text)

        with col2:
            st.subheader("Retrieved Subgraph Evidence")
            html_graph = build_pyvis_html(subgraph)
            components.html(html_graph, height=440)
            with st.expander("Inspect Raw Cypher Subgraph JSON"):
                st.json(subgraph)
