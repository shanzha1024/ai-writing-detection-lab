import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from writinglab.app import Handler


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.url=f'http://127.0.0.1:{cls.server.server_address[1]}'
        cls.client=urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(timeout=3)

    def test_home_page(self):
        with self.client.open(self.url,timeout=3) as response:
            self.assertIn('写作清晰度辅助',response.read().decode())

    def test_edit_round_trip(self):
        request=urllib.request.Request(self.url+'/api/edit',data=json.dumps({'text':'综上所述，增长12.5%。','authorized':True,'variant':'stock_prefaces','source':'licensed_ai'}).encode(),headers={'Content-Type':'application/json'})
        with self.client.open(request,timeout=3) as response:
            output=json.loads(response.read())
            self.assertEqual(output['text'],'增长12.5%。')
            self.assertEqual(output['provenance']['watermark_operations'],'none')

    def test_json_array_is_rejected(self):
        request=urllib.request.Request(self.url+'/api/edit',data=b'[]',headers={'Content-Type':'application/json'})
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.client.open(request,timeout=3)
        self.assertEqual(error.exception.code,400)
