"""Compact exports must fail closed after modification and preserve measurements."""
import json
import unittest
from pathlib import Path
from tests._util import scratch
from mo433.ioutil import sha256_file
from mo433.publication import portable, verify_export

class PublicationTests(unittest.TestCase):
    def test_paths_are_portable_without_changing_scientific_values(self):
        from mo433.paths import project_root
        source={'path':str(project_root()/'outputs/runs/x'), 'accuracy':0.123456789012345,
                'seed':17,'gpu':'RTX 4070','versions':{'torch':'2.5.1+cu124'}}
        cleaned=portable(source)
        self.assertEqual(cleaned['path'],'outputs/runs/x')
        self.assertEqual({k:v for k,v in cleaned.items() if k!='path'},
                         {k:v for k,v in source.items() if k!='path'})
        self.assertTrue(source['path'].startswith('/'))

    def test_missing_or_tampered_record_is_rejected(self):
        root=scratch('publication_manifest'); p=root/'measurement.json'
        p.write_text('{"accuracy": 0.75}')
        (root/'publication_manifest.json').write_text(json.dumps({'schema_version':1,'files':{
            p.name:{'export_sha256':sha256_file(p)}}}))
        self.assertEqual(verify_export(root)['verified_export_files'],1)
        p.write_text('{"accuracy": 0.99}')
        with self.assertRaisesRegex(ValueError,'modified'): verify_export(root)
        p.unlink()
        with self.assertRaisesRegex(ValueError,'missing'): verify_export(root)
