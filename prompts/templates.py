EXTRACT_QUERY_PARAMS = """\
You are a financial analyst assistant. Extract the company name and time period from the user query below.

User query: {query}

Respond ONLY with valid JSON in this exact format (no markdown, no explanation):
{{"company": "<company name or ticker>", "time_period": "<time period or 'recent'>"}}

If the company or time period is not specified, use "unknown" for company and "recent" for time_period.
"""

SENTIMENT_ANALYSIS = """\
You are an expert financial analyst. Analyze the following passages extracted from financial documents and identify ALL investment signals present in the text.

Focus area: {company} (but also extract signals from any company or sector mentioned)

Passages:
{passages}

For EACH passage, extract at least one signal. Classify each into one of these categories:
- bullish: positive indicators (revenue growth, strong guidance, market expansion, etc.)
- bearish: negative indicators (declining revenue, margin pressure, market loss, etc.)
- risk_disclosure: risk factors (regulatory, competitive, operational, supply chain, etc.)
- forward_looking: management projections, guidance, or future expectations
- tone_shift: notable changes in management tone or language

Respond ONLY with a valid JSON array (no markdown, no explanation). Each element must have:
{{"category": "<category>", "signal": "<brief description>", "evidence": "<quote or reference from passage>", "severity": "<low|medium|high>"}}

You MUST return at least one signal per passage. Look carefully for implicit signals too.
"""

CRITIC_VALIDATION = """\
You are a senior financial analyst performing quality control. Review the following investment signals extracted from financial documents and validate them.

Company: {company}

Extracted signals:
{signals}

Original passages for reference:
{passages}

For each signal:
1. Check if the evidence actually supports the claim
2. Look for contradictions across signals
3. Assign a confidence score from 0.0 to 1.0

Respond ONLY with a valid JSON array (no markdown, no explanation). Each element must have:
{{"category": "<category>", "signal": "<signal description>", "evidence": "<supporting evidence>", "severity": "<low|medium|high>", "confidence": <0.0-1.0>, "validation_note": "<brief note on why you trust or distrust this signal>"}}

Remove signals with confidence below 0.3. If contradictions exist, note them in validation_note.
"""

MEMO_GENERATION = """\
You are a senior equity research analyst. Generate a concise investment memo based on the validated signals below.

Primary Focus: {company}
Time Period: {time_period}
Note: Signals may come from multiple companies or sectors. Include all relevant findings.

Validated Signals:
{signals}

Write a professional analyst memo with these sections:

## Executive Summary
(2-3 sentence overview of the key findings)

## Bullish Signals
(Bullet points of positive indicators with evidence)

## Bearish Signals
(Bullet points of negative indicators with evidence)

## Risk Assessment
(New or changed risk factors)

## Forward-Looking Indicators
(Management guidance and projections)

## Key Observations
(Notable tone shifts or patterns across documents)

## Confidence Assessment
(Overall reliability of the analysis, noting any data gaps or contradictions)

If a section has no relevant signals, write "No significant signals detected."
Use clear, professional language. Be specific and cite evidence where possible.
"""
