from dotenv import load_dotenv

load_dotenv()
from functools import wraps
from flask import Flask, jsonify, Response, request, redirect, url_for, session, render_template_string
import flask
import os
import uuid
import json
from datetime import datetime, timedelta
from cache import MemoryCache

app = Flask(__name__, static_url_path='')
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-in-production")

# SETUP
cache = MemoryCache()

# NEW: Conversation context storage
conversation_contexts = {}  # {session_id: {messages: [], last_activity: datetime}}

# Custom Vanna setup from your notebook
from vanna.openai import OpenAI_Chat
from vanna.chromadb import ChromaDB_VectorStore


class MyVanna(ChromaDB_VectorStore, OpenAI_Chat):
    def __init__(self, config=None):
        ChromaDB_VectorStore.__init__(self, config=config)
        OpenAI_Chat.__init__(self, config=config)


# Initialize Vanna with your config
vn = MyVanna(config={
    'api_key': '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',
    'model': 'gpt-5-nano',
    'allow_llm_to_see_data': 'True',
    'collection_name': 'my-collection',
    'persist_directory': './chroma',
    'temperature': 1,
})

vn.allow_llm_to_see_data = True

# Connect to Microsoft SQL Server
vn.connect_to_mssql(
    odbc_conn_str='Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=HRCandidates;Uid=sa;Pwd=ammar;TrustServerCertificate=yes;')

df_information_schema = vn.run_sql("SELECT * FROM INFORMATION_SCHEMA.COLUMNS")
plan = vn.get_training_plan_generic(df_information_schema)
vn.train(plan=plan)
vn.train(
    documentation="The 'HRCandidates' database stores applicant information including skills, past companies, and salary expectations.")
vn.train(documentation=""" You are an AI recruitment assistant. Always be polite.""")
vn.train(documentation=""" Use Microsoft SQL Server syntax only """)
vn.train(documentation=""" Always select all columns from the database for your queries """)


# -------------------------
# NEW: Conversation Context Management
# -------------------------
def get_session_id():
    """Get or create session ID for conversation tracking"""
    if 'conversation_id' not in session:
        session['conversation_id'] = str(uuid.uuid4())
    return session['conversation_id']


def clean_old_conversations():
    """Clean conversations older than 24 hours"""
    cutoff_time = datetime.now() - timedelta(hours=24)
    to_remove = []
    for session_id, context in conversation_contexts.items():
        if context['last_activity'] < cutoff_time:
            to_remove.append(session_id)
    for session_id in to_remove:
        del conversation_contexts[session_id]


def update_conversation_context(session_id, question, sql, result_summary):
    """Replace the conversation context with only the most recent Q&A pair"""
    conversation_contexts[session_id] = {
        'last_question': question,
        'last_sql': sql,
        'last_result': result_summary,
        'last_activity': datetime.now(),
        'timestamp': datetime.now().isoformat()
    }


def get_conversation_context(session_id):
    """Get the most recent conversation context for the session"""
    if session_id not in conversation_contexts:
        return None
    return conversation_contexts[session_id]


def build_contextual_prompt(question, session_id):
    """Build a contextual prompt that includes the previous question only"""
    context = get_conversation_context(session_id)

    if not context or not context.get('last_question'):
        return question

    # Build context string with only the most recent interaction
    context_str = f"Previous question: {context['last_question']}\n"
    context_str += f"Previous SQL: {context['last_sql']}\n"
    context_str += f"Previous result: {context['last_result']}\n\n"

    contextual_question = f"{context_str}Current question (considering the previous context): {question}"
    return contextual_question


# -------------------------
# Authentication helpers (unchanged)
# -------------------------
AUTH_USERNAME = os.getenv("AUTH_USERNAME", "ffc")
AUTH_PASSWORD = os.getenv("AUTH_PASSWORD", "12345")

LOGIN_TEMPLATE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Login</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    body {
      font-family: Arial, sans-serif;
      margin: 0;
      padding: 0;
      color: #e6f1ff;
      background: url("sonatower.png") no-repeat center center fixed;
      background-size: cover;
    }
    body::before {
      content: "";
      position: fixed;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      background: rgba(10, 25, 47, 0.8);
      z-index: -1;
    }
    .wrap {
      max-width: 360px;
      margin: 12vh auto;
      background: #112240;
      padding: 24px 24px 28px;
      border-radius: 12px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.6);
    }
    h2 { margin: 0 0 10px; color: #ffffff; text-align: center; }
    h5 { margin: 0 0 18px; color: #a8b2d1; text-align: center; }
    label { display: block; font-size: 14px; margin: 12px 0 6px; color: #a8b2d1; }
    input[type=text], input[type=password] {
      width: 100%; height: 40px; padding: 0 10px;
      border: 1px solid #233554; border-radius: 8px;
      outline: none; background: #0d1b2a; color: #e6f1ff;
    }
    input[type=text]:focus, input[type=password]:focus {
      border-color: #64ffda; box-shadow: 0 0 5px #64ffda55;
    }
    .btn {
      width: 100%; height: 42px; margin-top: 16px;
      border: 0; border-radius: 8px; background: #2563eb;
      color: white; font-weight: 600; cursor: pointer; transition: background 0.2s;
    }
    .btn:hover { background: #1d4ed8; }
    .error { color: #ff4d4d; margin-top: 10px; min-height: 18px; text-align: center; }
    .hint { color: #8892b0; font-size: 12px; margin-top: 14px; text-align: center; }
  </style>
</head>
<body>
  <div class="wrap">
    <h2>FFC HR Dashboard</h2>
    <h5>Login Required</h5>
    <form method="POST">
      <label>Username</label>
      <input name="username" type="text" autocomplete="username" required />
      <label>Password</label>
      <input name="password" type="password" autocomplete="current-password" required />
      <button class="btn" type="submit">Login</button>
    </form>
    <div class="error">{{ error or "" }}</div>
    <div class="hint">Protected HR dashboard</div>
  </div>
</body>
</html>
"""


def requires_login(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if request.endpoint in ("login", "logout"):
            return f(*args, **kwargs)
        if not session.get("logged_in"):
            next_url = request.full_path if request.query_string else request.path
            return redirect(url_for("login", next=next_url))
        return f(*args, **kwargs)

    return wrapper


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        u = request.form.get("username", "")
        p = request.form.get("password", "")
        if u == AUTH_USERNAME and p == AUTH_PASSWORD:
            session["logged_in"] = True
            next_url = request.args.get("next") or url_for("root")
            return redirect(next_url)
        else:
            error = "Invalid username or password"
    return render_template_string(LOGIN_TEMPLATE, error=error)


@app.route("/logout", methods=["GET"])
def logout():
    session_id = session.get('conversation_id')
    if session_id and session_id in conversation_contexts:
        del conversation_contexts[session_id]
    session.clear()
    return redirect(url_for("login"))


# -------------------------
# ORIGINAL helper (unchanged)
# -------------------------
def requires_cache(fields):
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            id = request.args.get('id')
            if id is None:
                return jsonify({"type": "error", "error": "No id provided"})
            for field in fields:
                if cache.get(id=id, field=field) is None:
                    return jsonify({"type": "error", "error": f"No {field} found"})
            field_values = {field: cache.get(id=id, field=field) for field in fields}
            field_values['id'] = id
            return f(*args, **field_values, **kwargs)

        return decorated

    return decorator


# -------------------------
# API routes for continuous chat (MODIFIED for context)
# -------------------------
@app.route('/api/v0/generate_questions', methods=['GET'])
@requires_login
def generate_questions():
    return jsonify({
        "type": "question_list",
        "questions": vn.generate_questions(),
        "header": "Here are some questions you can ask:"
    })


@app.route('/api/v0/generate_sql', methods=['GET'])
@requires_login
def generate_sql():
    question = flask.request.args.get('question')
    if question is None:
        return jsonify({"type": "error", "error": "No question provided"})

    # Clean old conversations periodically
    clean_old_conversations()

    # Get session ID and build contextual prompt
    session_id = get_session_id()
    contextual_question = build_contextual_prompt(question, session_id)

    id = cache.generate_id(question=question)

    # Generate SQL with context
    sql = vn.generate_sql(question=contextual_question)

    cache.set(id=id, field='question', value=question)
    cache.set(id=id, field='contextual_question', value=contextual_question)
    cache.set(id=id, field='sql', value=sql)
    cache.set(id=id, field='session_id', value=session_id)

    return jsonify({
        "type": "sql",
        "id": id,
        "text": "Here are the results: ",
    })


@app.route('/api/v0/run_sql', methods=['GET'])
@requires_login
@requires_cache(['sql'])
def run_sql(id: str, sql: str):
    try:
        df = vn.run_sql(sql=sql)
        cache.set(id=id, field='df', value=df)

        # NEW: Update conversation context with most recent Q&A
        question = cache.get(id=id, field='question')
        session_id = cache.get(id=id, field='session_id')

        if question and session_id:
            # Create a summary of results for context
            result_summary = f"Found {len(df)} records"
            if len(df) > 0:
                columns = list(df.columns)
                result_summary += f" with columns: {', '.join(columns[:5])}"  # First 5 columns
                if len(columns) > 5:
                    result_summary += "..."

            update_conversation_context(session_id, question, sql, result_summary)

        return jsonify({
            "type": "df",
            "id": id,
            "df": df.to_json(orient='records'),
        })
    except Exception as e:
        return jsonify({
            "type": "error",
            "error": str(e),
        })


# NEW: Clear conversation context
@app.route('/api/v0/clear_context', methods=['POST'])
@requires_login
def clear_context():
    session_id = get_session_id()
    if session_id in conversation_contexts:
        del conversation_contexts[session_id]
    return jsonify({"success": True, "message": "Conversation context cleared"})


# NEW: Get conversation history (now returns only most recent)
@app.route('/api/v0/get_conversation_context', methods=['GET'])
@requires_login
def get_conversation_context_api():
    session_id = get_session_id()
    context = get_conversation_context(session_id)

    # Format for API response
    if context:
        return jsonify({
            "type": "conversation_context",
            "has_context": True,
            "last_question": context.get('last_question'),
            "last_result": context.get('last_result'),
            "timestamp": context.get('timestamp')
        })
    else:
        return jsonify({
            "type": "conversation_context",
            "has_context": False
        })


@app.route('/api/v0/download_csv', methods=['GET'])
@requires_login
@requires_cache(['df'])
def download_csv(id: str, df):
    csv = df.to_csv()
    return Response(
        csv,
        mimetype="text/csv",
        headers={"Content-disposition": f"attachment; filename={id}.csv"}
    )


@app.route('/api/v0/generate_plotly_figure', methods=['GET'])
@requires_login
@requires_cache(['df', 'question', 'sql'])
def generate_plotly_figure(id: str, df, question, sql):
    try:
        code = vn.generate_plotly_code(question=question, sql=sql,
                                       df_metadata=f"Running df.dtypes gives:\n {df.dtypes}")
        fig = vn.get_plotly_figure(plotly_code=code, df=df, dark_mode=False)
        fig_json = fig.to_json()
        cache.set(id=id, field='fig_json', value=fig_json)
        return jsonify({
            "type": "plotly_figure",
            "id": id,
            "fig": fig_json,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "type": "error",
            "error": str(e),
        })


@app.route('/api/v0/get_training_data', methods=['GET'])
@requires_login
def get_training_data():
    df = vn.get_training_data()
    return jsonify({
        "type": "df",
        "id": "training_data",
        "df": df.head(25).to_json(orient='records'),
    })


@app.route('/api/v0/remove_training_data', methods=['POST'])
@requires_login
def remove_training_data():
    id = flask.request.json.get('id')
    if id is None:
        return jsonify({
            "type": "error",
            "error": "No id provided",
        })
    if vn.remove_training_data(id=id):
        return jsonify({
            "success": True,
        })
    else:
        return jsonify({
            "type": "error",
            "error": "Couldn't remove training data",
        })


@app.route('/api/v0/train', methods=['POST'])
@requires_login
def add_training_data():
    question = flask.request.json.get('question')
    sql = flask.request.json.get('sql')
    ddl = flask.request.json.get('ddl')
    documentation = flask.request.json.get('documentation')
    try:
        id = vn.train(question=question, sql=sql, ddl=ddl, documentation=documentation)
        return jsonify({
            "id": id,
        })
    except Exception as e:
        print("TRAINING ERROR", e)
        return jsonify({
            "type": "error",
            "error": str(e),
        })


# Replace the generate_followup_questions endpoint and generate_data_summary function
# with these updated versions:

@app.route('/api/v0/generate_followup_questions', methods=['GET'])
@requires_login
@requires_cache(['df', 'question', 'sql'])
def generate_followup_questions(id: str, df, question, sql):
    """Send question, SQL, and retrieved data to LLM and return plain English response"""
    try:
        # Convert dataframe to JSON records (limit rows to avoid token overload)
        data_preview = df.head(10).to_dict(orient="records")

        # Get basic stats about the data
        total_rows = len(df)
        columns = list(df.columns)

        # Create a more structured prompt for better results
        prompt = f"""Based on the following information, provide a clear, concise summary of the results in plain English and highlight 2 candidates with most experience if present:

User's Question: {question}

SQL Query Executed:
{sql}

Data Summary:
- Total records found: {total_rows}
- Columns: {', '.join(columns)}

Sample Data (first 10 records):
{json.dumps(data_preview, indent=2, default=str)}

Please provide a clear explanation of what this data shows in response to the user's question. Focus on:
1. What was found
2. Key insights or patterns
3. Direct answer to the user's question

Keep the response conversational and easy to understand."""

        # Try multiple approaches to get LLM response
        response_text = None

        # Method 1: Try using generate_summary if it exists
        try:
            if hasattr(vn, 'generate_summary'):
                response_text = vn.generate_summary(question=question, sql=sql, df=df)
        except Exception as e:
            print(f"generate_summary failed: {e}")

        # Method 2: Try using ask method with better error handling
        if not response_text:
            try:
                raw_response = vn.ask(prompt)

                # Handle different response types
                if isinstance(raw_response, dict):
                    # Try different possible keys
                    response_text = (raw_response.get("answer") or
                                     raw_response.get("output") or
                                     raw_response.get("response") or
                                     raw_response.get("text") or
                                     str(raw_response))
                elif isinstance(raw_response, str):
                    response_text = raw_response
                else:
                    response_text = str(raw_response)

            except Exception as e:
                print(f"ask method failed: {e}")

        # Method 3: Try using the chat completion directly
        if not response_text:
            try:
                # Use OpenAI chat completion directly if available
                import openai

                client = openai.OpenAI(api_key=vn.config.get('api_key'))

                chat_response = client.chat.completions.create(
                    model=vn.config.get('model', 'gpt-3.5-turbo'),
                    messages=[
                        {"role": "system",
                         "content": "You are a helpful data analyst. Provide clear, concise summaries of query results."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=500
                )

                response_text = chat_response.choices[0].message.content

            except Exception as e:
                print(f"Direct OpenAI call failed: {e}")

        # Method 4: Fallback - Generate a basic summary ourselves
        if not response_text or response_text.strip() == "":
            response_text = f"""Based on your question "{question}", here's what I found:

The query returned {total_rows} record(s) with the following information:
- Columns included: {', '.join(columns)}

{f"Here are some sample results: {data_preview[:3]}" if data_preview else "No data was returned."}

This data directly addresses your question about the HR candidates database."""

        # Clean up the response
        response_text = response_text.strip()
        response_text = response_text.replace("\n", ""
                                                    ""
                                                    "")

        # Ensure we have some content
        if not response_text:
            response_text = f"Query completed successfully. Found {total_rows} records matching your criteria."

        # Save the summary to cache
        cache.set(id=id, field='data_summary', value=response_text)

        return Response(response_text, mimetype="text/plain", status=200)


    except Exception as e:
        print(f"Error in generate_followup_questions: {str(e)}")
        import traceback
        traceback.print_exc()

        # Fallback error response with basic info
        try:
            basic_summary = f"Query executed successfully. Found {len(df) if 'df' in locals() else 0} records."
            return Response(basic_summary, mimetype="text/plain", status=200)
        except:
            error_message = f"Unable to generate summary: {str(e)}"
            return Response(error_message, mimetype="text/plain", status=500)


@app.route('/api/v0/load_question', methods=['GET'])
@requires_login
@requires_cache(['question', 'sql'])
def load_question(id: str, question, sql):
    try:
        # Get optional fields that might not exist
        df = cache.get(id=id, field='df')
        fig_json = cache.get(id=id, field='fig_json')
        data_summary = cache.get(id=id, field='data_summary')

        response_data = {
            "type": "question_cache",
            "id": id,
            "question": question,
            "sql": sql,
        }

        # Only include fields that exist
        if df is not None:
            response_data["df"] = df.head(10).to_json(orient='records')

        if fig_json is not None:
            response_data["fig"] = fig_json

        if data_summary is not None:
            response_data["data_summary"] = data_summary

        return jsonify(response_data)

    except Exception as e:
        print(f"Error in load_question: {e}")
        return jsonify({
            "type": "error",
            "error": str(e),
        }), 500

# Add debugging endpoint to check what's in cache
@app.route('/api/v0/debug_cache', methods=['GET'])
@requires_login
def debug_cache():
    try:
        # This will help you see what's actually stored in cache
        all_questions = cache.get_all(field_list=['question'])
        cache_info = {
            "cache_size": len(all_questions) if all_questions else 0,
            "questions": all_questions,
            "cache_type": str(type(cache)),
        }
        return jsonify({
            "type": "debug_info",
            "cache_info": cache_info
        })
    except Exception as e:
        return jsonify({
            "type": "error",
            "error": str(e)
        }), 500


@app.route('/api/v0/get_question_history', methods=['GET'])
@requires_login
def get_question_history():
    try:
        # Get all cached questions
        questions = cache.get_all(field_list=['question'])

        # Ensure the response format matches what frontend expects
        return jsonify({
            "type": "question_history",
            "questions": questions if questions is not None else [],
        })
    except Exception as e:
        print(f"Error in get_question_history: {e}")
        return jsonify({
            "type": "error",
            "error": str(e),
            "questions": []
        }), 500


@app.route('/')
@requires_login
def root():
    return app.send_static_file('index.html')


if __name__ == '__main__':
    app.run(debug=True)