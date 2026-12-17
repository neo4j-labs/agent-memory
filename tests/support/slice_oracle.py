"""Small eager test oracle for the pre-paging slice selection at 63594bd7."""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import timedelta
from random import Random

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._slice_format import COUNTS, FORMAT, VERSION, closure, encoded, group_link
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.schema.manager import transfer_schema
from support.sync_cases import NOW


async def sample(memory):
    """A known readable graph and a few decoys that must never be selected."""
    rng = Random(515)
    nodes = {}

    def add(kind, key, space="org:", **props):
        label = "Statement" if kind in ("Fact", "Decision") else kind
        fields = dict(id=key, space=space, **props)
        if label == "Entity":
            fields["key"] = key
        if label in v2.MEMORY_LABELS:
            fields.update(identifier="public-" + key + "-" + kind, parentRevs=[])
        nodes[label, key] = dict(t="node", labels=sorted({kind, label}), key=key, props=fields)

    add("Message", "msg", "user:sam", userId="sam", agentId="desk", embedding=[0.25]*8, structEmbedding=[0.5]*2)
    add("Fact", "team", "team:red", teamId="red")
    add("Observation", "shared", "team:red", teamId="red", curated=True, sourceMsgIds=["msg"])
    add("Reflection", "unbound", "agent:desk", agentId="desk", sourceObsIds=["obs"])
    add("Observation", "obs", curated=True, createdAt=NOW)
    add("Reflection", "summary", curated=True, createdAt=NOW, sourceObsIds=["obs"])
    for i in range(11):
        add("Entity", f"e{i}", mentionCount=rng.randrange(8), createdAt=NOW,
            updatedAt=NOW + timedelta(hours=rng.randrange(5)), embedding=[rng.random() for _ in range(8)])
    for i in range(9):
        add("Fact", f"s{i}", saidAt=NOW + timedelta(hours=rng.randrange(4)), salience=rng.randrange(2))
    add("Decision", "e4", saidAt=NOW, updatedAt=NOW - timedelta(days=8), chosen="cheap")
    add("Alias", "alias", entityId="e4", norm="former")
    add("Skill", "sk", status="published", publishedVersionId="v")
    add("SkillVersion", "v", skillId="sk")
    add("SkillStep", "step", skillVersionId="v")
    for row in nodes.values():
        props = row["props"]
        labels = ":".join(row["labels"])
        await memory.store.write(f"CREATE (n:{labels}) SET n=$props", {"props": props})
    await memory.store.write(
        "MATCH (m:Message {id:'msg'}), (e:Entity {id:'e4'}), (a:Alias {id:'alias'}), (c:Statement {id:'s3'}), "
        "(s:Skill {id:'sk'}), (v:SkillVersion {id:'v'}), (p:SkillStep {id:'step'}), (r:Reflection {id:'summary'}), "
        "(o:Observation {id:'obs'}), (b:Entity {id:'e1'}), (d:Statement {id:'s8'}) "
        "CREATE (m)-[:MENTIONS]->(e), (a)-[:ALIAS_OF]->(e), (c)-[:ABOUT]->(e), (d)-[:GROUNDED_IN {id:'dd'}]->(c), "
        "(s)-[:HAS_VERSION]->(v)-[:HAS_STEP]->(p), (r)-[:GROUNDED_IN {id:'g'}]->(o), "
        "(e)-[:RELATED_TO {id:'loop'}]->(e), (b)-[:RELATED_TO {id:'x'}]->(e), "
        "(e)-[:RELATED_TO {id:'y'}]->(b), (e)-[:RELATED_TO {id:'z'}]->(b), "
        "(:Entity {id:'old',space:'org:',identifier:'previous',mergedInto:'middle'}), "
        "(:Entity {id:'middle',space:'org:',identifier:'middle-id',mergedInto:'e4'}), "
        "(:Observation {id:'unmarked',space:'org:'}), (:Observation {id:'expired',space:'org:',curated:true,supersededById:'obs'}), "
        "(:Observation {id:'unmarked-team',space:'team:red'}), (:Skill {id:'draft',space:'org:',status:'draft'}), "
        "(:Statement:Fact {id:'bound',space:'agent:desk',boundUserId:'lee'}), "
        "(:Withdrawal {space:'team:gone',identifier:'gone',rev:'old',origin:$origin,withdrawnAt:$now})",
        {"origin": memory.origin, "now": NOW})
    await memory.store.write("MATCH (r:Reflection {id:'unbound'}) SET r.sourceObsIds=['obs','expired','unmarked']", {})
    links = []
    order = ("Message", "Statement", "Entity", "Reflection", "Skill", "SkillVersion", "Alias")
    for label in order:
        for row in await memory.store.read(Q.snapshot_relationships_read(label),
                                           {"keys": [k for kind, k in nodes if kind == label]}):
            links.append(dict(t="rel", sourceLabel=label, targetLabel=Q.primary_label(row.pop("targetLabels")), **row))
    links.sort(key=lambda r: (order.index(r["sourceLabel"]), r["source"], r["target"], r["targetLabel"],
                              r["type"], r["props"].get("id", "")))
    return nodes, links, (await transfer_schema(memory.store)).properties()


def eager(graph, origin, budget, pins, vectors):
    """Rank all candidates and recompute the entire induced graph for each tentative prefix."""
    nodes, links, meta = graph
    parts = defaultdict(set)
    for row in links:
        group_link(parts, nodes, (row["sourceLabel"], row["source"]), (row["targetLabel"], row["target"]), row["type"])

    def rank(k):
        p = nodes[k]["props"]
        at = p.get("updatedAt") or p.get("saidAt") or p.get("createdAt")
        return ({"Entity": 0, "Skill": 2}.get(k[0], 1), k[1] != "e4",
                -p.get("salience", p.get("mentionCount", 0)), -at.timestamp() if at else 0, k)

    def internal(keys):
        return [r for r in links if (r["sourceLabel"], r["source"]) in keys and (r["targetLabel"], r["target"]) in keys]

    outside = {k for k, n in nodes.items() if n["props"]["space"] != "org:"}
    taken = set()
    size = 0
    for root in sorted((k for k in nodes.keys() - outside if k[0] in v2.MEMORY_LABELS), key=rank):
        candidate = taken | closure(parts, {root})
        charge = sum(len(encoded(r)) for r in [*(nodes[k] for k in candidate), *internal(candidate)])
        if len(candidate) > budget.max_items or charge > budget.max_bytes:
            break
        taken, size = candidate, charge
    selected = taken | outside
    missing = set(pins)
    for key, node in nodes.items():
        matches = {key[1], node["props"].get("identifier")} & set(pins)
        if matches:
            missing -= matches
            selected.update(closure(parts, {key}))
    redirects = []
    if "previous" in missing:
        selected.update(closure(parts, {("Entity", "e4")}))
        missing.remove("previous")
        redirects.append(dict(t="redirect", id="previous", identifier="previous", survivor="e4"))
    records = [nodes[k] for k in sorted(taken) + sorted(selected - taken)]
    if not vectors:
        records = [dict(n, props={k:v for k,v in n["props"].items() if not k.endswith(("Embedding", "embedding"))})
                   if "Message" in n["labels"] else n for n in records]
    records += internal(selected) + redirects + [dict(t="withdrawn", id=i) for i in pins if i in missing]
    records.append(dict(t="withdrawal", identifier="gone", rev="old", origin=origin, space="team:gone", at=NOW))
    counts = Counter(r["t"] for r in records)
    header = dict(format=FORMAT, version=VERSION, origin=origin, meta=meta, users=["sam"], agent="desk", complete=True,
                  personalVectors=vectors, budget=asdict(budget), budgetedBytes=size, budgetedNodes=len(taken),
                  spaces=["org:", "agent:desk", "team:gone", "team:red", "user:sam"],
                  **{name: counts[kind] for kind, name in COUNTS.items()})
    if vectors:
        header["graphDimensions"] = {"structEmbedding": 2}
    return header, records
