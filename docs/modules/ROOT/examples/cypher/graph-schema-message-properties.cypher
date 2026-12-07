MATCH (m:Message)
WITH count(m) AS messages, collect(m) AS all
UNWIND all AS m
UNWIND keys(m) AS property
RETURN property, count(*) AS onMessages, messages
ORDER BY property
