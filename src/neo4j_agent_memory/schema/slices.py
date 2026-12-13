"""Closed slice vocabulary. A wire field must be listed explicitly to cross stores."""

LABELS = {
    "Conversation": ("judgeRequestedAt judgeFailures judgeError task outcome success kind subject startedAt "
                     "completedAt durationMs tokenCount summarizeRequestedAt formerAgentId space agentId id "
                     "userId workspaceId sessionId createdAt updatedAt judgedVerdict judgedScore judgedReason "
                     "judgedBy judgedModel judgedPrompt judgedAt judgedFailures judgedError judgedSkipped "
                     "judgedMessageCount judgedLastMessageId").split(),
    "Message": ("afterStepId tokenCount space agentId id conversationId userId role content metadata index "
                "createdAt ingestedAt extractionStatus embedding salience structEmbedding retention "
                "retentionReason retentionPolicy retentionSince retentionDecidedAt retentionTouchedAt "
                "retentionRetrievedAt retentionRetrievals").split(),
    "Entity": ("stage prompt model principalId principalKind ontologyRevision space createdByAgent conflictId "
               "rev parentRevs identifier revAt id key name canonicalName normName type userId workspaceId "
               "description aliases embedding createdAt updatedAt origin mentionCount mergedInto mergedAt "
               "nameEmbedding salience structEmbedding betweenness neighbourhoodEmbedding").split(),
    "Alias": "space norm entityId id userId".split(),
    "ReasoningTrace": ("space agentId id conversationId userId workspaceId task taskEmbedding startedAt "
                       "updatedAt completedAt outcome success judgedVerdict judgedScore judgedReason judgedBy "
                       "judgedModel judgedPrompt judgedAt judgedFailures judgedError judgedSkipped "
                       "judgedTraceUpdatedAt").split(),
    "AgentStep": "space agentId id traceId conversationId stepNumber reasoning actionTaken result createdAt".split(),
    "ToolCall": ("space agentId id stepId conversationId toolName input output payloadFormat status durationMs "
                 "error createdAt").split(),
    "Tool": "toolName name createdAt lastUsedAt".split(),
    "Observation": ("stage prompt model principalId principalKind agentId space conflictId rev parentRevs "
                    "identifier revAt id conversationId content sourceMsgIds startIndex endIndex startTime "
                    "endTime embedding createdAt retention retentionReason retentionPolicy retentionSince "
                    "retentionDecidedAt retentionTouchedAt retentionRetrievedAt retentionRetrievals userId "
                    "supersededById teamId curated promotedAt promotedFrom promotedTeam").split(),
    "Reflection": ("stage prompt model principalId principalKind agentId space conflictId rev parentRevs "
                   "identifier revAt id content embedding inputKey startTime endTime createdAt conversationId "
                   "sourceObsIds supersededById userId kind sourceIds updatedAt teamId curated promotedAt "
                   "promotedFrom promotedTeam").split(),
    "Skill": ("stage prompt model principalId principalKind driftStatus driftReason publishedAt withdrawnRevs "
              "publishedBy publishedByKind agentId space conflictId rev parentRevs identifier revAt id origin "
              "userId workspaceId name description intent topics toolChain status latestVersionId "
              "publishedVersionId leaderTraceId embedding retiredAt retiredReason createdAt updatedAt").split(),
    "SkillVersion": ("emptied stage principalId principalKind revAt coverage qualityWarnings agentId space rev "
                     "parentRevs id skillId version skillMd procedureFormat distilledAt publishedAt "
                     "settingsDigest prompt model memberCount laterSuccesses laterFailures checkedAt "
                     "groundingScore provenanceJson redacted").split(),
    "SkillStep": ("coverage dependsOn agentId space id skillVersionId position kind name description why tool "
                  "expectStatus completionCriterion").split(),
    "SkillComponent": "agentId space id skillVersionId claimId kind title content".split(),
    "Statement": ("stage prompt model principalId principalKind releasedAt releasedBy releasedByKind space "
                  "agentId teamId boundUserId conflictId rev parentRevs identifier revAt id userId "
                  "conversationId text saidAt embedding validUntil salience structEmbedding retention "
                  "retentionReason retentionPolicy retentionSince retentionDecidedAt retentionTouchedAt "
                  "retentionRetrievedAt retentionRetrievals mergedInto curated promotedAt promotedFrom promotedTeam").split(),
    "Fact": "subject predicate object denial eventDate messageIndex kind".split(),
    "Preference": "category preference kind context".split(),
    "Decision": ("updatedAt chosen alternatives reason outcome status traceId effectiveDate origin "
                 "precedentCheckedAt").split(),
    "Community": ("stage prompt model principalId principalKind agentId space conflictId rev parentRevs "
                  "identifier revAt id userId size algorithm runSize runConfig runHash createdAt updatedAt "
                  "name summary summaryInputHash summaryPrompt summaryModel summarizedAt summaryFailures "
                  "summaryError").split(),
    "EntityPath": ("agentId space id userId method text textHash embedding length entityIds weight runHash "
                   "createdAt updatedAt").split(),
    "Ontology": "id name source createdAt workspaceDefault".split(),
    "OntologyRevision": "id ontologyId revision schema createdAt createdBy createdByKind".split(),
    "Agent": ("id workspaceId slug name description domain framework status deletedAt judgeOnComplete "
              "expectedTools criteriaRevision createdAt updatedAt").split(),
    "CriteriaRevision": "id agentId revision criteria createdAt createdBy createdByKind".split(),
}

RELATIONSHIPS = {
    "HAS_MESSAGE": "".split(),
    "HAS_STEP": "order".split(),
    "HAS_TRACE": "".split(),
    "USED_TOOL": "".split(),
    "INSTANCE_OF": "".split(),
    "INITIATED_BY": "".split(),
    "TRIGGERED_BY": "".split(),
    "TOUCHED": "".split(),
    "INFLUENCED": "source createdAt".split(),
    "MENTIONS": "".split(),
    "EXTRACTED_FROM": "".split(),
    "ALIAS_OF": "".split(),
    "HAS_OBSERVATION": "".split(),
    "HAS_REFLECTION": "".split(),
    "GROUNDED_IN": "sourceType role claimId status id".split(),
    "HAS_VERSION": "".split(),
    "HAS_COMPONENT": "".split(),
    "SUPERSEDES": "".split(),
    "CALLS": "".split(),
    "RELATED_TO": ("ontologyRevision space createdByAgent predicate id method firstSeenAt lastSeenAt "
                   "sourceMessages").split(),
    "WORKS_AT": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "FOUNDED_BY": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "LIVES_IN": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "LOCATED_IN": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "MEMBER_OF": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "SUBSIDIARY_OF": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "PARTICIPATED_IN": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "KNOWS": "ontologyRevision space createdByAgent id method firstSeenAt lastSeenAt sourceMessages".split(),
    "ABOUT": "".split(),
    "SUPERSEDED_BY": ("id probability closed method reason prompt model lane similarity stage decidedAt "
                      "decidedBy").split(),
    "RESTATES": "".split(),
    "CONTRADICTS": "id probability method reason prompt model lane similarity stage decidedAt".split(),
    "CHOSE": "".split(),
    "REJECTED": "".split(),
    "GOVERNED_BY": "".split(),
    "HAS_PRECEDENT": "method score".split(),
    "IN_COMMUNITY": "".split(),
    "STRUCT_SIMILAR": "score runHash".split(),
    "THROUGH": "position id".split(),
    "SUGGESTED_RELATION": "id score method commonNeighbours runHash createdAt".split(),
    "HAS_REVISION": "".split(),
    "USES_ONTOLOGY": "".split(),
    "HAS_CRITERIA": "".split(),
}

