import sqlite3
import unittest
from aria.cognition import Engine, Graph, ingest, initialize


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.execute('BEGIN')
        initialize(self.db)
        self.e=Engine(self.db)
        self.q='What is the capital of Norvia?'
        self.i=0

    def teach(self,line,source='first',scope='global'):
        self.i+=1
        return ingest(self.db,line,kind='text',stream=source,byte=self.i,scope=scope)

    def test_tentative_and_strict(self):
        self.teach('The capital of Norvia is Luma.')
        self.db.commit()
        self.assertEqual(self.e.ask(self.q)['stop'],'tentative')
        self.assertEqual(self.e.ask(self.q,allow_observed=False)['answer'],'')
        self.assertEqual(self.e.ask(self.q,'private')['answer'],'')
        self.assertFalse(self.e.ask(dict(subject='Norvia',relation='capital'))['answer'])
        self.assertEqual(self.e.ask(dict(subject='Norvia',relation='capital'),allow_observed=True)['answer'],'Luma')

    def test_conflict_and_repeat(self):
        self.teach('The capital of Norvia is Luma.')
        a=self.e.ask(self.q)['confidence']
        self.teach('The capital of Norvia is Luma.')
        self.assertEqual(a,self.e.ask(self.q)['confidence'])
        self.teach('The capital of Norvia is Orin.','second')
        self.assertEqual(self.e.ask(self.q)['stop'],'ambiguous')
        self.teach('The capital of Norvia is Luma.','third')
        self.assertEqual(self.e.ask(self.q)['answer'],'Luma')

    def test_review(self):
        self.teach('The capital of Norvia is Luma.')
        self.teach('The capital of Zavia is Rina.')
        other='What is the capital of Zavia?'
        a=self.e.ask(other)['confidence']
        Graph(self.db).review_assertion(target_stream='first',target_byte=1,
            verdict='contradict',confidence=.9,source='judge',stream='judge',byte=1)
        self.assertFalse(self.e.ask(self.q)['answer'])
        self.assertLess(self.e.ask(other)['confidence'],a)

    def test_new_extraction(self):
        self.assertEqual(self.teach('Luma resides in Norvia.'),1)
        self.assertEqual(self.e.ask('Where does Luma live?')['answer'],'Norvia')
        self.assertEqual(self.teach('Does Luma reside in Norvia?'),0)

    def test_learned_verb(self):
        for i,(x,y) in enumerate([('Ravi','Bea'),('Tora','Jin')]):
            ingest(self.db,dict(subject=x,relation='guides',value=y,excerpt=x+' zorps '+y+'.'),
                   kind='fact',stream='verified',byte=i,trust=.9)
        self.assertEqual(self.teach('Nila zorps Lina.'),1)
        self.assertEqual(self.e.ask('What is the guides of Nila?')['answer'],'Lina')
        self.assertEqual(self.teach('Nila zorps Lina.','other','private'),0)

    def test_negative_and_verified(self):
        self.teach('The capital of Norvia is Luma.')
        self.teach('The capital of Norvia is not Luma.','other')
        self.assertFalse(self.e.ask(self.q)['answer'])
        ingest(self.db,dict(subject='Norvia',relation='capital',value='Eris'),
               kind='fact',stream='verified',byte=2,trust=.99)
        self.assertEqual(self.e.ask(self.q)['answer'],'Eris')

    def test_year(self):
        self.teach('Nila was born in Paris.')
        self.assertFalse(self.e.ask('When was Nila born?')['answer'])

    def test_source_agreement_without_reviews(self):
        self.teach('The capital of Norvia is Luma.')
        self.teach('The capital of Zavia is Rina.')
        before=self.e.ask(self.q)['confidence']
        self.teach('The capital of Zavia is Rina.', 'other')
        after=self.e.ask(self.q)['confidence']
        self.assertGreater(after,before)
        self.teach('The capital of Zavia is Rina.', 'other')
        self.assertEqual(after,self.e.ask(self.q)['confidence'])
