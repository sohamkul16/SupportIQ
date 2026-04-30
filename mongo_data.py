from pymongo import MongoClient
from sentence_transformers import SentenceTransformer


uri = "mongodb+srv://sohamk_db_user:soham1612@training.wkx79nm.mongodb.net/?authSource=admin&retryWrites=true&w=majority"

client = MongoClient(uri)

db = client["Project"]
collection = db["SupportIQ"]

collection.insert_one({"test": "working"})

print("✅ Insert successful")
# 🔥 NEW HIGH-QUALITY DATA
rag_data = [

"""Issue: Flask application works but returns empty JSON response

Description:
The API endpoint executes without errors, but the response contains empty or null data. This can confuse frontend systems expecting valid data.

Root Causes:
- Incorrect query logic
- Data not fetched properly
- Serialization issue

Solution:
1. Print data before returning:
   print(data)

2. Verify database query results.

3. Ensure correct JSON conversion:
   return jsonify(data)

4. Check if data is None or empty.

5. Debug step-by-step.

Expected Outcome:
API returns valid populated JSON response.
""",

"""Issue: MongoDB aggregation pipeline returning incorrect results

Description:
Aggregation queries return unexpected or incorrect data.

Root Causes:
- Incorrect pipeline stages
- Wrong field references

Solution:
1. Break pipeline into smaller stages.
2. Print intermediate outputs.
3. Verify field names.
4. Test queries in MongoDB Compass.

Expected Outcome:
Correct aggregated data output.
""",

"""Issue: LLaMA model ignores context in RAG

Description:
Model generates answers not related to retrieved context.

Root Causes:
- Weak prompt
- Too much irrelevant context

Solution:
1. Use strong instruction:
   "Answer only from provided context"

2. Reduce context size.
3. Improve retrieval quality.
4. Use top relevant chunks only.

Expected Outcome:
Model answers strictly based on context.
""",

"""Issue: Flask app returns 405 Method Not Allowed

Description:
API endpoint rejects request due to incorrect HTTP method.

Root Causes:
- Route not configured for method
- Client using wrong method

Solution:
1. Define method:
   @app.route('/api', methods=['POST'])

2. Check client request method.
3. Test using Postman.

Expected Outcome:
Correct method accepted and processed.
""",

"""Issue: Database connection works but data inconsistent

Description:
Data retrieved does not match expected values.

Root Causes:
- Multiple data sources
- Stale cache

Solution:
1. Disable caching temporarily.
2. Verify database consistency.
3. Check write operations.

Expected Outcome:
Consistent and correct data retrieval.
""",

"""Issue: Python script crashes without error message

Description:
Script exits silently without showing any error.

Root Causes:
- Exception not logged
- Output suppressed

Solution:
1. Add logging.
2. Wrap code in try-except.
3. Print debug statements.

Expected Outcome:
Error becomes visible for debugging.
""",

"""Issue: Flask API returns HTML instead of JSON

Description:
API endpoint returns HTML error page instead of JSON.

Root Causes:
- Exception not handled
- Default error response

Solution:
1. Add error handler:
   @app.errorhandler(500)

2. Return JSON error.
3. Debug root exception.

Expected Outcome:
Consistent JSON responses.
""",

"""Issue: MongoDB query slow with large dataset

Description:
Queries become slow as data grows.

Root Causes:
- No indexing
- Full collection scan

Solution:
1. Create indexes.
2. Use projection.
3. Limit results.

Expected Outcome:
Optimized query performance.
""",

"""Issue: LLaMA response cut off mid-answer

Description:
Generated answer is incomplete.

Root Causes:
- Token limit reached

Solution:
1. Increase max tokens.
2. Reduce prompt size.
3. Optimize context.

Expected Outcome:
Complete answer generated.
""",

"""Issue: Flask app throws UnicodeDecodeError

Description:
App fails when handling non-ASCII data.

Root Causes:
- Encoding mismatch

Solution:
1. Use UTF-8 encoding.
2. Handle input properly.
3. Validate data source.

Expected Outcome:
Proper handling of all characters.
""",

"""Issue: API returns stale data after update

Description:
Updated data is not reflected in API response.

Root Causes:
- Caching
- Delayed writes

Solution:
1. Clear cache.
2. Verify DB write success.
3. Refresh data source.

Expected Outcome:
Latest data returned.
""",

"""Issue: Docker image builds but container crashes

Description:
Container starts then exits immediately.

Root Causes:
- Incorrect CMD
- Missing dependencies

Solution:
1. Check Dockerfile CMD.
2. Install dependencies.
3. View logs:
   docker logs <id>

Expected Outcome:
Container runs continuously.
""",

"""Issue: Python multiprocessing not improving performance

Description:
Parallel execution does not speed up tasks.

Root Causes:
- GIL limitation
- Improper implementation

Solution:
1. Use multiprocessing module.
2. Avoid shared memory conflicts.
3. Benchmark performance.

Expected Outcome:
Improved execution speed.
""",

"""Issue: Flask session data lost between requests

Description:
Session variables reset unexpectedly.

Root Causes:
- Secret key missing
- Session config issue

Solution:
1. Set secret key:
   app.secret_key = "key"

2. Configure session storage.

Expected Outcome:
Session persists across requests.
""",

"""Issue: MongoDB duplicate key error

Description:
Insert fails due to duplicate unique field.

Root Causes:
- Unique index conflict

Solution:
1. Check existing data.
2. Use upsert if needed.
3. Handle exception.

Expected Outcome:
Controlled data insertion.
""",

"""Issue: API returns inconsistent status codes

Description:
Different endpoints return different status codes for same scenario.

Root Causes:
- No standardization

Solution:
1. Define API standards.
2. Use consistent status codes.
3. Document API behavior.

Expected Outcome:
Uniform API responses.
""",

"""Issue: LLaMA generates overly verbose responses

Description:
Model produces unnecessarily long answers.

Root Causes:
- No response constraint

Solution:
1. Add prompt constraint:
   "Keep answer concise"

2. Limit tokens.

Expected Outcome:
Concise and relevant answers.
""",

"""Issue: Flask app fails on large file upload

Description:
Uploading large files causes server crash.

Root Causes:
- File size limit
- Memory usage

Solution:
1. Increase limit:
   app.config['MAX_CONTENT_LENGTH']

2. Stream uploads.
3. Validate file size.

Expected Outcome:
Large files handled safely.
""",

"""Issue: MongoDB connection pool exhausted

Description:
Too many connections lead to failure.

Root Causes:
- No connection reuse

Solution:
1. Use connection pooling.
2. Close unused connections.
3. Monitor usage.

Expected Outcome:
Stable DB connections.
""",

"""Issue: External API returns intermittent failures

Description:
Third-party API fails randomly.

Root Causes:
- Network instability
- API rate limits

Solution:
1. Implement retry logic.
2. Add timeout handling.
3. Log failures.

Expected Outcome:
Reliable API integration.
"""

]

# 🔹 Insert into Mongo
for text in rag_data:
    embedding = model.encode(text).tolist()
    collection.insert_one({
        "text": text,
        "embedding": embedding
    })

print("✅ Inserted more production-level RAG data into MongoDB")