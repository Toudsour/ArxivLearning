import gzip
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import llm_library as lib

def archive(files):
    output=io.BytesIO()
    with tarfile.open(fileobj=output,mode='w:gz') as tar:
        for name,content in files.items():
            info=tarfile.TarInfo(name);info.size=len(content)
            tar.addfile(info,io.BytesIO(content))
    return output.getvalue()

class LibraryTests(unittest.TestCase):
    def test_source_keeps_assets(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            self.assertEqual(lib.unpack_source(archive({'main.tex':br'\documentclass{article}',
                           'figures/chart.pdf':b'figure','refs.bib':b'refs'}),p),'source')
            self.assertEqual((p/'figures/chart.pdf').read_bytes(),b'figure')

    def test_rejects_traversal_and_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):lib.unpack_source(archive({'../escape.tex':b'bad'}),Path(td))
            b=io.BytesIO()
            with tarfile.open(fileobj=b,mode='w') as t:
                info=tarfile.TarInfo('bad');info.type=tarfile.SYMTYPE;info.linkname='/tmp/escape';t.addfile(info)
            with self.assertRaises(ValueError):lib.unpack_source(b.getvalue(),Path(td))

    def test_source_pdf_and_invalid_content(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(lib.unpack_source(b'%PDF-1.5\n%%EOF',Path(td)),'pdf')
            with self.assertRaises(ValueError):lib.unpack_source(b'<html>network error</html>',Path(td))
            self.assertTrue(lib.valid_pdf(b'%PDF-1.5\n%%EOF'))
            self.assertFalse(lib.valid_pdf(b'<html>PDF download error</html>'))
            with self.assertRaises(ValueError):lib.unpack_source(archive({'main.tex':b'not latex'}),Path(td))

    def test_plain_and_gzip_tex(self):
        with tempfile.TemporaryDirectory() as td:
            for data in [br'\documentclass{article}',gzip.compress(br'\documentclass{article}')]:
                self.assertEqual(lib.unpack_source(data,Path(td)),'source')

    def test_page_challenge_and_publication_date(self):
        with self.assertRaises(lib.FetchError):lib.parse_page(b'<html><title>Just a moment...</title></html>')
        body=b'<html><title>Model release</title><meta property="article:published_time" content="2026-01-02"><body>'+b'Official research model description. '*10+b'</body></html>'
        s,p,t=lib.parse_page(body)
        self.assertEqual(lib.page_date(s,p,t),'2026-01-02')

    def test_earliest_visible_abbreviated_date(self):
        body=b'<html><title>Release</title><body>Apr 16, 2026. Model release. A reference mentions May 4, 2026. '+b'Official model details. '*10+b'</body></html>'
        s,p,t=lib.parse_page(body)
        self.assertEqual(lib.page_date(s,p,t),'2026-04-16')

    def test_metadata_refresh_preserves_files(self):
        class FakeClient:
            events=[]
            def get(self,url):return b'<html><title>Model</title><body>'+b'Model description. '*20+b'</body></html>',{'final_url':url}
        item={'key':'refresh','family':'F','model':'Old label','date':'2020-01-01','page_url':'https://example.org/model'}
        with tempfile.TemporaryDirectory() as td,patch.object(lib,'LIB',Path(td)):
            m,_=lib.download(item,FakeClient())
            checksum=lib.digest(Path(td)/m['directory']/'page.html')
            item.update(model='Correct label',date='2020-01-02')
            lib.dump(Path(td)/'catalog.json',{'included':[item]})
            self.assertEqual(lib.refresh_verified(),1)
            target=Path(td)/'F'/'2020-01-02. Correct label'
            self.assertEqual(lib.digest(target/'page.html'),checksum)
            self.assertFalse((Path(td)/m['directory']).exists())

    def test_resume_checksum_and_failure_classification(self):
        class FakeClient:
            def __init__(self,fail=False):self.events=[];self.fail=fail;self.calls=0
            def get(self,url):
                self.calls+=1
                if self.fail:raise lib.FetchError('connection interrupted','network_error')
                return b'<html><title>Official model</title><body>'+b'Model technical description. '*20+b'</body></html>',{'final_url':url}
        item={'key':'example','family':'Family','model':'Example','date':'2026-01-01','page_url':'https://example.org/model'}
        with tempfile.TemporaryDirectory() as td,patch.object(lib,'LIB',Path(td)):
            client=FakeClient(True)
            m,skip=lib.download(item,client)
            self.assertEqual(m['status'],'pending');self.assertEqual(m['error_kind'],'network_error')
            client=FakeClient()
            m,skip=lib.download(item,client)
            self.assertEqual(m['status'],'html');self.assertFalse(skip)
            m,skip=lib.download(item,client)
            self.assertTrue(skip);self.assertEqual(client.calls,1)
            p=Path(td)/m['directory']/'page.html';p.write_text('corrupted')
            m,skip=lib.download(item,client)
            self.assertFalse(skip);self.assertEqual(client.calls,2)

    def test_windows_checkout_preserves_archived_hash(self):
        with tempfile.TemporaryDirectory() as td, patch.object(lib.os,'linesep','\r\n'):
            path=Path(td)/'main.tex'
            path.write_bytes(b'first\nlast\n')
            record={'bytes':path.stat().st_size,'sha256':lib.digest(path)}
            path.write_bytes(b'first\r\nlast\r\n')
            self.assertTrue(lib.matches_file(path,record))
            path.write_bytes(b'first\r\nlost\r\n')
            self.assertFalse(lib.matches_file(path,record))
            path.write_bytes(b'\x00binary\n')
            record={'bytes':path.stat().st_size,'sha256':lib.digest(path)}
            path.write_bytes(b'\x00binary\r\n')
            self.assertFalse(lib.matches_file(path,record))

    def test_source_links_and_paths_are_portable(self):
        class LocalClient:
            events=[]
            def get(self,url):
                return archive({'main.tex':br'\documentclass{article}'}),{'final_url':url}
        with tempfile.TemporaryDirectory() as td,patch.object(lib,'LIB',Path(td)):
            sources=Path(td)/'_sources';sources.mkdir()
            (sources/'arxiv-test.xml').write_bytes(b'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
                 b'<id>https://arxiv.org/abs/2501.00001v1</id><title>Example</title>'
                 b'<published>2025-01-01</published><updated>2025-01-01</updated></entry></feed>')
            item={'key':'paper','arxiv':'2501.00001','family':'F','model':'Example'}
            m,_=lib.download(item,LocalClient())
            self.assertEqual(m['directory'],'F/2025-01-01. Example')
            self.assertEqual(m['metadata_evidence'],'_sources/arxiv-test.xml')
            self.assertIn('source/main.tex',[f['path'] for f in m['files']])
            self.assertEqual((Path(td)/m['directory']/'source.url').read_bytes(),
                             b'https://arxiv.org/abs/2501.00001\n')

    def test_pdf_only(self):
        class PDFClient:
            events=[]
            def get(self,url):return b'%PDF-1.5\n%%EOF',{'final_url':url}
        with tempfile.TemporaryDirectory() as td,patch.object(lib,'LIB',Path(td)):
            item={'key':'pdf','family':'F','model':'PDF','date':'2020-01-01','pdf_url':'https://example.org/paper.pdf'}
            m,_=lib.download(item,PDFClient())
            self.assertEqual(m['status'],'pdf')
            self.assertEqual(m['urls'],[item['pdf_url']])

if __name__=='__main__':unittest.main()
