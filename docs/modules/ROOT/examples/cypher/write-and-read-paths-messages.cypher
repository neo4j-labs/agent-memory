MATCH (m:Message {userId: 'alice', conversationId: 'restaurants'})
RETURN m.index AS `index`, m.role AS role, m.createdAt AS createdAt, m.ingestedAt AS ingestedAt,
       m.extractionStatus AS extractionStatus
ORDER BY `index`
