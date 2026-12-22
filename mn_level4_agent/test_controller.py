"""Contract test only; never represented as actual Qwen inference."""
import io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from agent import Library,choose
class Test(unittest.TestCase):
    def test_valid(self):
        with tempfile.TemporaryDirectory() as d:
            lib=Library(Path(d));log=io.StringIO()
            response={'message':{'content':json.dumps({'action':'acquire:pos','reason':'test fixture'})}}
            with patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())):
                self.assertEqual(choose(lib,['acquire:pos'],'live','fixture',log),'acquire:pos')
            self.assertEqual(json.loads(log.getvalue())['selected'],'acquire:pos')
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            lib=Library(Path(d));log=io.StringIO()
            response={'message':{'content':json.dumps({'action':'delete:pos','reason':'test fixture'})}}
            with patch('urllib.request.urlopen',return_value=io.BytesIO(json.dumps(response).encode())):
                with self.assertRaises(RuntimeError):choose(lib,['acquire:pos'],'live','fixture',log)
            self.assertFalse(lib.state['active']);self.assertIn('invalid action',log.getvalue())
if __name__=='__main__':unittest.main()
