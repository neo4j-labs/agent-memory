MATCH (s:Statement:Fact {userId: 'alice'})
MATCH (m:Message {userId: 'alice', conversationId: s.conversationId})
WITH s, min(m.createdAt) AS conversationBegan, max(m.createdAt) AS conversationEnded
RETURN s.text AS fact, s.saidAt AS saidAt, s.validUntil AS validUntil, conversationBegan, conversationEnded
ORDER BY fact
