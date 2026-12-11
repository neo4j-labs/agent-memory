"""Cypher statements used by session distillation."""


# --- Cypher -----------------------------------------------------------------

# NULL sorts last in ascending order, so messages written before ``index``
# existed fall back to their timestamps.
_SESSION_MESSAGES = """
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
RETURN m.id AS id, m.role AS role, m.content AS content,
       toString(m.timestamp) AS timestamp,
       coalesce(m.statements_extracted, false) AS statements_extracted,
       m.topic_start AS topic_start
ORDER BY m.index ASC, m.timestamp ASC, m.id ASC
"""

_SET_TOPIC_STARTS = """
UNWIND $rows AS row
MATCH (m:Message {id: row.id})
SET m.topic_start = row.probability
"""

# Summaries written before there were two levels of detail are of the first.
_MARK_SUMMARY_DETAIL = """
MATCH (s:Summary {session_id: $session_id})
WHERE s.detail IS NULL
SET s.detail = 'stretch'
"""

_EXISTING_SUMMARY_SPANS = """
MATCH (s:Summary {session_id: $session_id, detail: $detail})
RETURN s.start_index AS start_index, s.end_index AS end_index
"""

_DELETE_SUMMARIES_AT = """
MATCH (s:Summary {session_id: $session_id, detail: $detail})
WHERE s.start_index IN $starts
DETACH DELETE s
"""

_STORE_STATEMENTS = """
MATCH (m:Message {id: $message_id})
SET m.statements_extracted = true
WITH m
CALL {
    WITH m
    UNWIND $facts AS fact
    CREATE (f:Fact {
        id: fact.id,
        subject: fact.subject,
        predicate: fact.predicate,
        object: fact.object,
        text: fact.text,
        event_date: fact.event_date,
        denial: fact.denial,
        denial_probability: fact.denial_probability,
        support: fact.support,
        said_at: $said_at,
        session_id: $session_id,
        message_index: $message_index,
        confidence: 1.0,
        embedding: fact.embedding,
        valid_from: $timestamp,
        valid_until: null,
        created_at: datetime(),
        metadata: $metadata
    })
    CREATE (f)-[:EXTRACTED_FROM]->(m)
    RETURN count(f) AS facts
}
CALL {
    WITH m
    UNWIND $preferences AS pref
    CREATE (p:Preference {
        id: pref.id,
        category: pref.category,
        preference: pref.preference,
        context: null,
        kind: pref.kind,
        instruction_probability: pref.instruction_probability,
        support: pref.support,
        said_at: $said_at,
        session_id: $session_id,
        message_index: $message_index,
        confidence: 1.0,
        embedding: pref.embedding,
        valid_from: m.timestamp,
        created_at: datetime(),
        metadata: $metadata
    })
    CREATE (p)-[:EXTRACTED_FROM]->(m)
    RETURN count(p) AS preferences
}
CALL {
    WITH m
    UNWIND $decisions AS decision
    CREATE (d:Decision {
        id: decision.id,
        text: decision.text,
        chosen: decision.chosen,
        alternatives: decision.alternatives,
        reason: decision.reason,
        status: decision.status,
        commit_probability: decision.commit_probability,
        support: decision.support,
        decided_on: $said_at,
        effective_date: decision.effective_date,
        session_id: $session_id,
        message_index: $message_index,
        confidence: 1.0,
        embedding: decision.embedding,
        valid_from: $timestamp,
        valid_until: null,
        created_at: datetime(),
        metadata: $metadata
    })
    CREATE (d)-[:EXTRACTED_FROM]->(m)
    RETURN count(d) AS decisions
}
RETURN facts, preferences, decisions
"""

_SESSION_DECISIONS = """
MATCH (d:Decision {session_id: $session_id})
RETURN d.id AS id, d.text AS text, d.chosen AS chosen, d.alternatives AS alternatives,
       d.reason AS reason, d.status AS status, d.message_index AS message_index,
       d.decided_on AS decided_on, d.effective_date AS effective_date,
       coalesce(d.reconciled, false) AS reconciled
ORDER BY d.message_index ASC, d.id ASC
"""

# The decision index covers every session, hence the over-fetch.
_EARLIER_SIMILAR_DECISIONS = """
MATCH (d:Decision {id: $id})
CALL db.index.vector.queryNodes('decision_embedding_idx', $fetch, d.embedding)
YIELD node, score
WHERE node.session_id = $session_id
  AND node.message_index < d.message_index
  AND score >= $min_score
RETURN node.id AS id, score
ORDER BY score DESC
LIMIT $limit
"""

_SESSION_ENTITY_NAMES = """
MATCH (c:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(:Message)
      -[:MENTIONS]->(e:Entity)
RETURN DISTINCT e.id AS id, e.name AS name
"""

_SESSION_STATEMENT_TEXTS = """
CALL {
    MATCH (s:Fact {session_id: $session_id}) RETURN s.id AS id, 'Fact' AS label, s.text AS text
    UNION ALL
    MATCH (s:Decision {session_id: $session_id})
    RETURN s.id AS id, 'Decision' AS label, s.text AS text
    UNION ALL
    MATCH (s:Preference {session_id: $session_id})
    RETURN s.id AS id, 'Preference' AS label, s.preference AS text
}
RETURN id, label, text
"""

# One query per label, so that each statement is found through its id constraint.
_LINK_STATEMENT_ENTITIES = """
UNWIND $rows AS row
MATCH (s:{label} {{id: row.statement}})
MATCH (e:Entity {{id: row.entity}})
MERGE (s)-[:ABOUT]->(e)
"""

_LINK_DECISION_ENTITIES = """
UNWIND $rows AS row
MATCH (d:Decision {id: row.decision})
MATCH (e:Entity {id: row.entity})
FOREACH (_ IN CASE WHEN row.chosen THEN [1] ELSE [] END | MERGE (d)-[:CHOSE]->(e))
FOREACH (_ IN CASE WHEN row.chosen THEN [] ELSE [1] END | MERGE (d)-[:REJECTED]->(e))
"""

# A later decision that replaces an earlier one. The earlier decision is closed
# only when the judge is sure; a weaker link stays as evidence.
_APPLY_DECISION_RELATIONS = """
UNWIND $rows AS row
MATCH (n:Decision {id: row.new})
MATCH (e:Decision {id: row.earlier})
MERGE (e)-[r:SUPERSEDED_BY]->(n)
SET r.probability = row.probability, r.judge = $judge
FOREACH (_ IN CASE WHEN row.probability >= $close_above THEN [1] ELSE [] END |
    SET e.status = 'reversed', e.valid_until = coalesce(e.valid_until, n.valid_from)
)
"""

_MARK_DECISIONS_RECONCILED = """
MATCH (d:Decision) WHERE d.id IN $ids
SET d.reconciled = true
"""

# Relationships judged with a probability. ``valid_until`` is a hard statement
# other queries rely on, so it is set only above ``$close_above``.
_APPLY_JUDGED_FACT_RELATIONS = """
UNWIND $rows AS row
MATCH (n:Fact {id: row.new})
MATCH (e:Fact {id: row.earlier})
FOREACH (_ IN CASE WHEN row.relation = 'update' THEN [1] ELSE [] END |
    MERGE (e)-[r:SUPERSEDED_BY]->(n)
    SET r.probability = row.probability, r.judge = $judge
)
FOREACH (_ IN CASE WHEN row.relation = 'update' AND row.probability >= $close_above
              THEN [1] ELSE [] END |
    SET e.valid_until = coalesce(e.valid_until, n.valid_from)
)
FOREACH (_ IN CASE WHEN row.relation = 'same' THEN [1] ELSE [] END |
    MERGE (n)-[r:RESTATES]->(e)
    SET r.probability = row.probability, r.judge = $judge
)
"""

_APPLY_JUDGED_CONFLICTS = """
MATCH (d:Fact {id: $denial})
UNWIND $rows AS row
MATCH (o:Fact {id: row.id})
MERGE (d)-[r:CONTRADICTS]->(o)
SET r.probability = row.probability, r.judge = $judge
"""

_MARK_MESSAGE_DONE = """
MATCH (m:Message {id: $message_id})
SET m.statements_extracted = true
"""

_UNRECONCILED_FACTS = """
MATCH (f:Fact {session_id: $session_id})
WHERE f.reconciled IS NULL AND f.embedding IS NOT NULL
RETURN f.id AS id, f.text AS text, f.message_index AS message_index, f.said_at AS said_at,
       f.subject AS subject, f.predicate AS attribute, f.object AS value,
       coalesce(f.denial, false) AS denial
ORDER BY f.message_index ASC, f.id ASC
"""

# The fact index covers every session, hence the over-fetch.
_EARLIER_SIMILAR_FACTS = """
UNWIND $ids AS fact_id
MATCH (f:Fact {id: fact_id})
CALL db.index.vector.queryNodes('fact_embedding_idx', $fetch, f.embedding)
YIELD node, score
WHERE node.session_id = $session_id
  AND node.message_index < f.message_index
  AND score >= $min_score
WITH fact_id, node, score ORDER BY score DESC
WITH fact_id, collect({id: node.id, text: node.text, message_index: node.message_index,
                       said_at: node.said_at, subject: node.subject,
                       attribute: node.predicate, value: node.object,
                       denial: coalesce(node.denial, false),
                       score: score})[..$limit] AS earlier
RETURN fact_id, earlier
"""

# What the user had said up to a denial, the denial's own message included.
_STATEMENTS_BEFORE_DENIAL = """
MATCH (d:Fact {id: $id})
CALL db.index.vector.queryNodes('fact_embedding_idx', $fetch, d.embedding)
YIELD node, score
WHERE node.session_id = $session_id
  AND node.id <> d.id
  AND node.message_index <= d.message_index
  AND NOT coalesce(node.denial, false)
  AND score >= $min_score
RETURN node.id AS id, node.text AS text, node.message_index AS message_index,
       node.said_at AS said_at, score
ORDER BY score DESC
LIMIT $limit
"""

_APPLY_CONFLICTS = """
MATCH (d:Fact {id: $denial})
UNWIND $ids AS other_id
MATCH (o:Fact {id: other_id})
MERGE (d)-[:CONTRADICTS]->(o)
"""

# User messages that resemble a denial; the caller keeps those said up to it.
_MESSAGES_LIKE_FACT = """
MATCH (d:Fact {id: $id})
CALL db.index.vector.queryNodes('message_embedding_idx', $fetch, d.embedding)
YIELD node, score
MATCH (:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(node)
WHERE node.role = 'user'
RETURN node.id AS id, node.content AS content, toString(node.timestamp) AS timestamp, score
ORDER BY score DESC
"""

# A conflict found in a message that no recorded statement covers becomes a
# statement of its own.
_STORE_CONFLICTING_STATEMENT = """
MATCH (d:Fact {id: $denial})
MATCH (m:Message {id: $message_id})
CREATE (f:Fact {
    id: $id,
    subject: '',
    predicate: '',
    object: '',
    text: $text,
    event_date: null,
    denial: false,
    said_at: $said_at,
    session_id: $session_id,
    message_index: $message_index,
    confidence: 1.0,
    embedding: $embedding,
    valid_from: $timestamp,
    valid_until: null,
    reconciled: true,
    created_at: datetime(),
    metadata: $metadata
})
CREATE (f)-[:EXTRACTED_FROM]->(m)
MERGE (d)-[r:CONTRADICTS]->(f)
SET r.probability = $probability, r.judge = $judge
"""

_APPLY_FACT_RELATIONS = """
UNWIND $rows AS row
MATCH (n:Fact {id: row.new})
MATCH (e:Fact {id: row.earlier})
FOREACH (_ IN CASE WHEN row.relation = 'update' THEN [1] ELSE [] END |
    MERGE (e)-[:SUPERSEDED_BY]->(n)
    SET e.valid_until = coalesce(e.valid_until, n.valid_from)
)
FOREACH (_ IN CASE WHEN row.relation = 'same' THEN [1] ELSE [] END |
    MERGE (n)-[:RESTATES]->(e)
)
"""

_MARK_FACTS_RECONCILED = """
MATCH (f:Fact) WHERE f.id IN $ids
SET f.reconciled = true
"""

# A preference stated again later, in nearly the same words, replaces the
# earlier wording. The newest restatement wins.
_SUPERSEDE_RESTATED_PREFERENCES = """
MATCH (a:Preference {session_id: $session_id})
WHERE a.embedding IS NOT NULL AND NOT (a)-[:SUPERSEDED_BY]->()
CALL {
    WITH a
    CALL db.index.vector.queryNodes('preference_embedding_idx', $fetch, a.embedding)
    YIELD node, score
    WHERE node.session_id = $session_id
      AND node.message_index > a.message_index
      AND coalesce(node.kind, 'preference') = coalesce(a.kind, 'preference')
      AND score >= $min_score
    RETURN node ORDER BY node.message_index DESC LIMIT 1
}
MERGE (a)-[:SUPERSEDED_BY]->(node)
SET a.valid_until = coalesce(a.valid_until, node.valid_from)
RETURN count(*) AS superseded
"""

_EXISTING_SUMMARY_STARTS = """
MATCH (s:Summary {session_id: $session_id, detail: $detail})
RETURN s.start_index AS start_index
"""

_STORE_SUMMARY = """
MATCH (c:Conversation {session_id: $session_id})
WITH c ORDER BY c.created_at DESC LIMIT 1
MERGE (s:Summary {session_id: $session_id, start_index: $start_index, detail: $detail})
ON CREATE SET s.id = $id, s.created_at = datetime()
SET s.end_index = $end_index, s.text = $text, s.start_time = $start_time,
    s.embedding = $embedding
MERGE (c)-[:HAS_SUMMARY]->(s)
"""

_SUMMARIES_WITHOUT_EMBEDDING = """
MATCH (s:Summary {session_id: $session_id})
WHERE s.embedding IS NULL AND s.text IS NOT NULL
RETURN s.id AS id, s.text AS text
ORDER BY s.id ASC
LIMIT $limit
"""

_SET_SUMMARY_EMBEDDINGS = """
UNWIND $rows AS row
MATCH (s:Summary {id: row.id})
SET s.embedding = row.embedding
"""
