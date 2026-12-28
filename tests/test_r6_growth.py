import io, json, sqlite3, tempfile, unittest
from pathlib import Path
from aria.cognition import Engine, Graph, ingest, initialize, pipeline
from aria3 import fresh, train, read_batch


class GrowingTraining(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.execute('BEGIN')
        initialize(self.db)

    def test_untrimmed(self):
        data = [str(i) for i in range(2200)] + ['a'*7000]
        self.assertEqual(pipeline.retain_replay(self.db,data,'a'),2201)
        self.assertEqual(pipeline.retain_replay(self.db,data,'b'),2201)
        self.assertEqual(pipeline.replay_budget(self.db,'x',160,1.5),240)
        self.assertEqual(len(set(pipeline.replay_sample(self.db,'x',0,240))),240)
        self.assertIn(data[-1],pipeline.replay_sample(self.db,'x',0,5000))

    def test_rollbacks(self):
        pipeline.retain_replay(self.db,['one'],'a')
        self.db.commit()
        self.db.execute('BEGIN')
        self.assertEqual(pipeline.retain_replay(self.db,['two'],'a'),2)
        self.db.rollback()
        self.db.execute('BEGIN')
        self.assertEqual(pipeline.retain_replay(self.db,['three'],'a'),2)
        self.assertEqual(set(pipeline.replay_sample(self.db,'y',0,30)),{'one','three'})

    def test_large_record(self):
        line = b'A'*70000+b'\n'
        self.assertEqual(read_batch(io.BytesIO(line),1),([line],len(line)))
        word='M' * 300
        self.assertEqual(ingest(self.db,word+' resides in West.',kind='text',stream='t',byte=0),1)

    def test_path(self):
        for i in range(10):
            Graph(self.db).add('item'+str(i),'next','item'+str(i+1),stream='x',byte=i)
        q={'subject':'item0','path':['next']*10}
        self.assertEqual(Engine(self.db).ask(q,budget=12000)['answer'],'item10')

    def test_low_weight(self):
        Graph(self.db).add('Ria','holds','Pen',weight=.2,trust=.9,stream='x',byte=0)
        z=Engine(self.db).ask('What does Ria hold?')
        self.assertEqual(z['answer'],'Pen')
        self.assertAlmostEqual(z['confidence'],.18)

    def test_observations(self):
        ingest(self.db,{'question':'What is the capital of Tal?','answer':'Rin'},
               kind='qa',stream='a',byte=1,trust=.3)
        ingest(self.db,{'text':'Lena lives in Tal.'},kind='sentence',stream='a',byte=2,trust=.3)
        self.assertEqual(self.db.execute("SELECT count(*) FROM r6_assertions WHERE status='observed'").fetchone()[0],2)
        self.assertEqual(Engine(self.db).ask('What is the capital of Tal?')['stop'],'tentative')

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            fresh(p/'test.db',2,width=32,history_limit=600,anchor_limit=160)
            (p/'text').write_text('A fox roams.\nA hawk flies.\n')
            (p/'manifest').write_text(json.dumps([dict(path='text',kind='text')]))
            kw=dict(devices='cpu',batch_rows=17000,window=320,replay_rate=1.)
            train(p/'test.db',p/'manifest',limit_rows=1,**kw)
            self.assertEqual(train(p/'test.db',p/'manifest',**kw)['replayed_records'],1)

    def test_long_question(self):
        prefix = ' '.join('word'+str(i) for i in range(85))
        for i,name in enumerate(('Rena','Hana','Sara')):
            data=dict(question=prefix+' '+name+' ?',answer='place'+str(i))
            if i<2:
                data.update(subject=name,relation='works_at')
            self.assertEqual(ingest(self.db,data,kind='qa',stream='x',byte=i,trust=.95),1)
        self.assertEqual(Engine(self.db).ask(prefix+' Sara ?')['answer'],'place2')

    def test_feature_growth(self):
        graph=Graph(self.db)
        for i in range(12):
            graph.features('global',['label','@'],'holds','forward','item'+str(i),'s')
        self.assertEqual(self.db.execute("SELECT weight FROM r6_features WHERE feature='label'").fetchone()[0],12)
        graph.contrast('global',['feat'+str(i) for i in range(100)],'holds','opens')
        self.assertEqual(self.db.execute("SELECT count(*) FROM r6_features WHERE feature LIKE 'feat%'").fetchone()[0],200)

    def test_rule_chains(self):
        from aria.cognition.rules import candidates, predicts, validate, _canonical_program
        for n in (4, 8, 20):
            def ex(prefix):
                return [(prefix+str(i),'step',prefix+str(i+1)) for i in range(n)]
            raw,=candidates(ex('a')[::-1], ('a0','reach','a'+str(n)))
            rule=validate(json.loads(_canonical_program(json.loads(raw))))
            self.assertTrue(predicts(rule,ex('b'),('b0','reach','b'+str(n))))
            self.assertFalse(predicts(rule,ex('b')[:-1],('b0','reach','b'+str(n))))
