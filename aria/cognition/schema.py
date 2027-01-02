"""Versioned, additive ARIA 3 knowledge schema. All writes are caller-transactional."""
import json
VERSION=1
DDL=(
"""CREATE TABLE IF NOT EXISTS r6_pending_lessons(
 scope TEXT NOT NULL, kind TEXT NOT NULL, family TEXT NOT NULL, example INTEGER NOT NULL,
 PRIMARY KEY(scope,kind,family,example)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_supervision(stream TEXT,start INTEGER,kind TEXT,reference TEXT,context TEXT,weight REAL,PRIMARY KEY(stream,start,kind,reference)) WITHOUT ROWID""",
"CREATE INDEX IF NOT EXISTS r6_supervision_lookup ON r6_supervision(kind,reference)",
"""CREATE TABLE IF NOT EXISTS r6_learning_policy(stream TEXT PRIMARY KEY,version INTEGER,context_windows INTEGER,prompt_windows INTEGER) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_turn(stream TEXT PRIMARY KEY,next_byte INTEGER,prompt TEXT) WITHOUT ROWID""",
"CREATE TABLE IF NOT EXISTS r6_meta(id INTEGER PRIMARY KEY CHECK(id=1),version INTEGER NOT NULL,revision INTEGER NOT NULL DEFAULT 0)",
"CREATE TABLE IF NOT EXISTS r6_nodes(id INTEGER PRIMARY KEY,kind TEXT NOT NULL,key TEXT NOT NULL,label TEXT NOT NULL,UNIQUE(kind,key))",
"CREATE TABLE IF NOT EXISTS r6_aliases(scope TEXT NOT NULL,alias TEXT NOT NULL,node INTEGER NOT NULL REFERENCES r6_nodes(id),source TEXT NOT NULL,PRIMARY KEY(scope,alias,node,source)) WITHOUT ROWID",
"CREATE TABLE IF NOT EXISTS r6_predicates(id INTEGER PRIMARY KEY,key TEXT UNIQUE NOT NULL,label TEXT NOT NULL,cardinality TEXT NOT NULL CHECK(cardinality IN ('one','many')),domain TEXT,range_type TEXT)",
"""CREATE TABLE IF NOT EXISTS r6_assertions(id INTEGER PRIMARY KEY,scope TEXT NOT NULL,subject INTEGER NOT NULL REFERENCES r6_nodes(id),predicate INTEGER NOT NULL REFERENCES r6_predicates(id),object INTEGER NOT NULL REFERENCES r6_nodes(id),negative INTEGER NOT NULL CHECK(negative IN (0,1)),trust REAL NOT NULL CHECK(trust BETWEEN 0 AND 1),weight REAL NOT NULL CHECK(weight BETWEEN 0 AND 1),status TEXT NOT NULL CHECK(status IN ('verified','observed','legacy','hypothesis')),stream TEXT NOT NULL,byte INTEGER NOT NULL,ordinal INTEGER NOT NULL,source TEXT NOT NULL,excerpt TEXT NOT NULL,version INTEGER,valid_from INTEGER,valid_to INTEGER,qualifiers TEXT NOT NULL DEFAULT '{}',UNIQUE(stream,byte,ordinal))""",
"CREATE INDEX IF NOT EXISTS r6_by_subject ON r6_assertions(scope,subject,predicate,id)",
"CREATE INDEX IF NOT EXISTS r6_by_object ON r6_assertions(scope,predicate,object,subject,id)",
"CREATE INDEX IF NOT EXISTS r6_by_predicate ON r6_assertions(scope,predicate,subject,id)",
"""CREATE TABLE IF NOT EXISTS r6_patterns(scope TEXT NOT NULL,pattern TEXT NOT NULL,predicate INTEGER NOT NULL REFERENCES r6_predicates(id),direction TEXT NOT NULL CHECK(direction IN ('forward','inverse')),subject INTEGER NOT NULL REFERENCES r6_nodes(id),source TEXT NOT NULL,PRIMARY KEY(scope,pattern,predicate,direction,subject,source)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_examples(id INTEGER PRIMARY KEY,family TEXT NOT NULL,scope TEXT NOT NULL,payload TEXT NOT NULL,positive INTEGER NOT NULL,stream TEXT NOT NULL,byte INTEGER NOT NULL,ordinal INTEGER NOT NULL,UNIQUE(stream,byte,ordinal))""",
"""CREATE TABLE IF NOT EXISTS r6_rules(id INTEGER PRIMARY KEY,scope TEXT NOT NULL,family TEXT NOT NULL,program TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('candidate','accepted','rejected')),support INTEGER NOT NULL,negative_hits INTEGER NOT NULL,confidence REAL NOT NULL,source TEXT NOT NULL,UNIQUE(scope,family,program))""",
"""CREATE TABLE IF NOT EXISTS r6_feedback(id INTEGER PRIMARY KEY,scope TEXT NOT NULL,kind TEXT NOT NULL,query TEXT NOT NULL,expected TEXT,evidence TEXT NOT NULL,priority REAL NOT NULL,completed INTEGER NOT NULL DEFAULT 0)""",
"""CREATE TABLE IF NOT EXISTS r6_feedback_origins(
 feedback INTEGER PRIMARY KEY REFERENCES r6_feedback(id), scope TEXT NOT NULL,
 target TEXT NOT NULL, source TEXT NOT NULL, stream TEXT NOT NULL, byte INTEGER NOT NULL)""",
"CREATE INDEX IF NOT EXISTS r6_feedback_by_target ON r6_feedback_origins(scope,target)",
"""CREATE TABLE IF NOT EXISTS r6_features(scope TEXT NOT NULL,feature TEXT NOT NULL,predicate INTEGER NOT NULL REFERENCES r6_predicates(id),direction TEXT NOT NULL,weight REAL NOT NULL,examples INTEGER NOT NULL,PRIMARY KEY(scope,feature,predicate,direction)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_skills(id INTEGER PRIMARY KEY,key TEXT NOT NULL,scope TEXT NOT NULL,preconditions TEXT NOT NULL,steps TEXT NOT NULL,outcomes TEXT NOT NULL,source TEXT NOT NULL,UNIQUE(scope,key))""",
"""CREATE TABLE IF NOT EXISTS r6_skill_trials(id INTEGER PRIMARY KEY,skill INTEGER NOT NULL REFERENCES r6_skills(id),success INTEGER NOT NULL,observation TEXT NOT NULL,source TEXT NOT NULL)""",
"""CREATE TABLE IF NOT EXISTS r6_streams(position INTEGER PRIMARY KEY,name TEXT NOT NULL,digest TEXT NOT NULL,kind TEXT NOT NULL,scope TEXT NOT NULL,trust REAL NOT NULL,UNIQUE(name,digest))""",
"""CREATE TABLE IF NOT EXISTS r6_metrics(stream TEXT NOT NULL,kind TEXT NOT NULL,count INTEGER NOT NULL,PRIMARY KEY(stream,kind)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_stream_sources(position INTEGER PRIMARY KEY REFERENCES r6_streams(position),source TEXT NOT NULL,language_mode TEXT NOT NULL CHECK(language_mode IN ('auto','joint','semantic')))""",
"""CREATE TABLE IF NOT EXISTS r6_run_modes(stream TEXT PRIMARY KEY,mode TEXT NOT NULL CHECK(mode IN ('joint','semantic')),batch_rows INTEGER NOT NULL,replay_rate REAL NOT NULL) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_replay(key TEXT PRIMARY KEY,source TEXT NOT NULL,payload TEXT NOT NULL) WITHOUT ROWID""",
"CREATE INDEX IF NOT EXISTS r6_replay_source_key ON r6_replay(source,key)",
"""CREATE TABLE IF NOT EXISTS r6_replay_evidence(
 key TEXT NOT NULL REFERENCES r6_replay(key) ON DELETE CASCADE,
 assertion INTEGER NOT NULL REFERENCES r6_assertions(id),
 PRIMARY KEY(key,assertion)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_training_geometry(stream TEXT PRIMARY KEY,window INTEGER NOT NULL,engine TEXT NOT NULL) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_batch_execution(stream TEXT NOT NULL,start INTEGER NOT NULL,engine TEXT NOT NULL,window INTEGER NOT NULL,retries INTEGER NOT NULL,PRIMARY KEY(stream,start)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_batches(stream TEXT NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,rows INTEGER NOT NULL,accepted INTEGER NOT NULL,lexical_tokens INTEGER NOT NULL,decoder_updates INTEGER NOT NULL,decoder_tokens INTEGER NOT NULL,decoder_target_tokens INTEGER NOT NULL,replay_records INTEGER NOT NULL,loss REAL,PRIMARY KEY(stream,start)) WITHOUT ROWID""",
"""CREATE TABLE IF NOT EXISTS r6_evidence_reviews(id INTEGER PRIMARY KEY,assertion INTEGER NOT NULL REFERENCES r6_assertions(id),reviewer TEXT NOT NULL,verdict TEXT NOT NULL CHECK(verdict IN ('support','contradict','uncertain')),score REAL NOT NULL CHECK(score BETWEEN 0 AND 1),stream TEXT NOT NULL,byte INTEGER NOT NULL,ordinal INTEGER NOT NULL,reason TEXT NOT NULL,UNIQUE(stream,byte,ordinal))""",
"CREATE INDEX IF NOT EXISTS r6_review_target ON r6_evidence_reviews(assertion,reviewer,id)",
"CREATE INDEX IF NOT EXISTS r6_verified_subject ON r6_assertions(scope,subject,predicate) WHERE status='verified'",

)
def require_tx(db):
 if not db.in_transaction: raise RuntimeError("ARIA 3 writes require an active transaction")
def enabled(db):
 row=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='r6_meta'").fetchone()
 if not row:return False
 v=db.execute("SELECT version FROM r6_meta WHERE id=1").fetchone()
 if v!=(VERSION,):raise ValueError("Unsupported ARIA3 schema")
 return True
def initialize(db):
 require_tx(db)
 already=enabled(db)
 for sql in DDL:db.execute(sql)
 if not already:db.execute("INSERT INTO r6_meta VALUES(1,?,0)",(VERSION,))
def bump(db):
 require_tx(db)
 db.execute("UPDATE r6_meta SET revision=revision+1 WHERE id=1")
def revision(db):
 return db.execute("SELECT revision FROM r6_meta WHERE id=1").fetchone()[0]
def metric(db,stream,kind,count=1):
 require_tx(db);db.execute("INSERT INTO r6_metrics VALUES(?,?,?) ON CONFLICT(stream,kind) DO UPDATE SET count=count+excluded.count",(stream,kind,count))
def js(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))
