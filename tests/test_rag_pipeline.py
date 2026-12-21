from copy import deepcopy
import json
import unittest

from tcm.rag_pipeline import RagPipeline,assemble,validate,payload,LIMITS


def result():
    return {'status':'evidence_found','method':'bm25','request':{},'latency_ms':1,
            'release_content_id':'release','index_sha256':'index','structured_hits':[],
            'hits':[{'kind':'pdf_field','entry_id':name,'name':name,'label':'贮藏','scope':'prepared_slices',
                     'text':text,'chunk_id':name+':field','evidence':[{'block_id':name,'source':{'source_pdf_page':2}}]}
                    for name,text in [('甲草','【贮藏】置干燥处。'),('乙草','【贮藏】置通风干燥处。')]]}


class Search:
    def __init__(self,value=None):self.value=value or result();self.calls=0
    def search(self,*args,**kwargs):self.calls+=1;return self.value


def draft(p):
    return {'findings':[{'kind':'shared_phrase','phrase':'干燥',
                         'supports':[{'evidence_id':s['id'],'quote':s['text']} for s in p['sources']]}]}


class Model:
    def __init__(self,answer=draft):
        self.answer=answer;self.calls=0;self.stats={'requests':0,'outcome':'not_dispatched','usage':{}}
    def generate(self,p):
        self.calls+=1;self.stats.update(requests=1,outcome='http_200')
        return {'content':json.dumps(self.answer(p),ensure_ascii=False),'stats':self.stats}


class PipelineTests(unittest.TestCase):
    def test_original_has_sources_and_no_model_request(self):
        model=Model();r=RagPipeline(Search(),model).run('比较甲草乙草贮藏')
        self.assertEqual(r['status'],'original');self.assertEqual(model.calls,0)
        self.assertIn('[E1]',r['message']);self.assertEqual(r['bundle']['sources'][0]['provenance']['chunk_id'],'甲草:field')

    def test_composition_is_one_request_with_checked_literal_comparison(self):
        model=Model();r=RagPipeline(Search(),model).run('比较两条记录',True)
        self.assertEqual(r['status'],'composed');self.assertEqual(model.calls,1)
        self.assertIn('共有原文片段：“干燥”',r['message'])
        self.assertFalse(r['validation']['free_paraphrase_semantics_verified'])
        self.assertEqual(r['composition_effect'], 'reorganized')
        self.assertEqual(set(payload('问题',r['bundle'])['sources'][0]),{'id','kind','name','label','scope','text','truncated'})

    def test_full_excerpts_identical_to_original_are_marked_without_extra_call(self):
        def excerpts(p):
            return {'findings': [{'kind': 'excerpt', 'supports': [{'evidence_id': s['id'], 'quote': s['text']}]}
                                 for s in p['sources']]}
        model = Model(excerpts)
        original = RagPipeline(Search(), model).run('资料')
        composed = RagPipeline(Search(), model).run('资料', True)
        self.assertEqual(composed['message'], original['message'])
        self.assertEqual(composed['composition_effect'], 'unchanged')
        self.assertIn('与原文展示一致', composed['composition_note'])
        self.assertEqual(model.calls, 1)

    def test_repeated_supports_are_rendered_once_without_provider_retest(self):
        def answer(p):
            d=draft(p);d['findings'].append({'kind':'parallel_records','supports':d['findings'][0]['supports']})
            return d
        r=RagPipeline(Search(),Model(answer)).run('比较资料',True)
        self.assertEqual(r['message'].count('【贮藏】置干燥处。'),1)
        self.assertNotIn('原始记录对照：',r['message'])

    def test_forged_reference_quote_shared_phrase_or_free_prose_falls_back_without_retry(self):
        def modified(change):
            def answer(p):d=draft(p);change(d);return d
            return answer
        changes=[lambda d:d['findings'][0]['supports'][0].update(evidence_id='E6'),
                 lambda d:d['findings'][0]['supports'][0].update(quote='药效保证。'),
                 lambda d:d['findings'][0].update(phrase='治愈'),
                 lambda d:d.update(conclusion='具有临床疗效'),
                 lambda d:d['findings'][0]['supports'].pop()]
        for change in changes:
            model=Model(modified(change));r=RagPipeline(Search(),model).run('比较资料',True)
            self.assertEqual(r['status'],'original_fallback');self.assertEqual(model.calls,1)
            self.assertIn('【贮藏】',r['message']);self.assertNotIn('临床疗效',r['message'])

    def test_missing_ambiguous_and_out_of_scope_do_not_call_model(self):
        for status in ('missing_field','clarification_required','reference_unresolved'):
            source=result();source.update(status=status,hits=[])
            model=Model();r=RagPipeline(Search(source),model).run('查甲草的注意',True)
            self.assertEqual(r['status'],status);self.assertEqual(model.calls,0)
        search=Search();r=RagPipeline(search,Model()).run('帮我治愈肺癌',True)
        self.assertEqual(r['status'],'out_of_scope');self.assertEqual(search.calls,0)

    def test_disabled_partial_and_truncated_evidence_return_originals_without_generation(self):
        r=RagPipeline(Search()).run('比较资料',True)
        self.assertEqual(r['reason'],'generation_disabled')
        for update in ('partial','long','many'):
            source=result()
            if update=='partial':source['status']='partial_evidence'
            elif update=='long':source['hits'][0]['text']='正文'*700+'。'
            else:source['hits']=source['hits']*4
            model=Model();r=RagPipeline(Search(source),model).run('比较资料',True)
            self.assertEqual(r['status'],'original_fallback');self.assertEqual(model.calls,0)
            self.assertLessEqual(sum(len(s['text']) for s in r['bundle']['sources']),LIMITS['total_source_chars'])

    def test_timeout_keeps_unknown_request_and_returns_originals(self):
        class Timeout(Model):
            def generate(self,p):self.calls+=1;self.stats.update(requests=1,outcome='unknown');raise TimeoutError('secret')
        model=Timeout();r=RagPipeline(Search(),model).run('比较资料',True)
        self.assertEqual(r['stats']['outcome'],'unknown');self.assertEqual(model.calls,1)
        self.assertNotIn('secret',json.dumps(r));self.assertEqual(r['status'],'original_fallback')

    def test_clipped_negation_and_cross_kind_common_phrase_rejected(self):
        source=result();source['hits'][0]['text']='【注意】不宜与乙草同用。'
        b=assemble(source)
        bad={'findings':[{'kind':'excerpt','supports':[{'evidence_id':'E1','quote':'宜与乙草同用。'}]},
                         {'kind':'excerpt','supports':[{'evidence_id':'E2','quote':b['sources'][1]['text']}]}]}
        with self.assertRaisesRegex(ValueError,'complete'):validate(bad,b)
        b=assemble(result());d=draft(payload('问题',b));b['sources'][1]['kind']='etcm_json'
        with self.assertRaises(ValueError):validate(d,b)

    def test_pdf_excerpt_cannot_drop_negation_at_an_inline_closing_bracket(self):
        source = result()
        text = '【贮藏】不得将【待归\n档】资料放入一号柜。请另行登记。'
        source['hits'] = [dict(source['hits'][0], name='档案室', text=text)]
        for quote, status in [('资料放入一号柜。', 'original_fallback'),
                              ('不得将【待归\n档】资料放入一号柜。', 'composed'),
                              ('请另行登记。', 'composed')]:
            with self.subTest(quote=quote):
                model = Model(lambda _: {'findings': [{'kind': 'excerpt', 'supports': [
                    {'evidence_id': 'E1', 'quote': quote}]}]})
                answer = RagPipeline(Search(source), model).run('核对档案室贮藏原文', True)
                self.assertEqual(answer['status'], status)
                self.assertEqual(model.calls, 1)
                if status == 'original_fallback':
                    self.assertEqual(answer['reason'], 'citation_or_literal_support_rejected')
                    self.assertFalse(answer['validation']['citation_and_literal_support'])
                    self.assertIn(text + ' [E1]', answer['message'])
                else:
                    self.assertIn(quote + ' [E1]', answer['message'])

    def test_english_pdf_quote_accepts_complete_separately_cited_sentences(self):
        source = result()
        text = 'Do not remove the archive clip. Ask a staff member if it blocks reading.'
        source['hits'] = [dict(source['hits'][0], name='Archive notice', text=text)]
        sentences = ['Do not remove the archive clip.', 'Ask a staff member if it blocks reading.']
        model = Model(lambda _: {'findings': [
            {'kind': 'excerpt', 'supports': [{'evidence_id': 'E1', 'quote': q}]} for q in sentences]})
        answer = RagPipeline(Search(source), model).run('Quote the handling restriction and alternative.', True)
        self.assertEqual(answer['status'], 'composed')
        self.assertEqual([f['supports'][0]['quote'] for f in answer['draft']['findings']], sentences)
        self.assertEqual(answer['bundle']['sources'][0]['text'], text)
        self.assertEqual(answer['bundle']['sources'][0]['provenance']['evidence'][0]['source']['source_pdf_page'], 2)
        self.assertEqual(model.calls, 1)

    def test_english_pdf_full_sentence_can_end_after_a_marked_dotted_section_reference(self):
        first = 'Do not release a folder unless the sign-off is logged in §§ 12.4 and 12.7.'
        second = 'Ask the custodian before moving a signed copy.'
        text = first + ' ' + second
        source = result()
        source['hits'] = [dict(source['hits'][0], text=text)]
        model = Model(lambda _: {'findings': [
            {'kind': 'excerpt', 'supports': [{'evidence_id': 'E1', 'quote': q}]} for q in (first, second)]})
        answer = RagPipeline(Search(source), model).run('Quote the restriction and the following instruction.', True)
        self.assertEqual(answer['status'], 'composed')
        self.assertEqual([f['supports'][0]['quote'] for f in answer['draft']['findings']], [first, second])
        self.assertEqual(answer['bundle']['sources'][0]['source_char_range'], [0, len(text)])
        self.assertEqual(answer['bundle']['sources'][0]['provenance']['evidence'][0]['source']['source_pdf_page'], 2)

    def test_english_pdf_quote_rejects_mid_sentence_dots_at_both_edges(self):
        cases = [
            ('Do not remove the U.S. Records from the sleeve.', 'Do not remove the U.S.', 'Records from the sleeve.'),
            ('Do not release the folder before Dr. Green signs.', 'Do not release the folder before Dr.', 'Green signs.'),
            ('Consult staff before moving items, e.g. Lantern folders in this cart.',
             'Consult staff before moving items, e.g.', 'Lantern folders in this cart.'),
            ('Keep the cover closed if the gap is 1.5 mm or less.',
             'Keep the cover closed if the gap is 1.', '5 mm or less.'),
            ('Do not copy the folder until Sec. 12.4 is checked.',
             'Do not copy the folder until Sec. 12.', '4 is checked.'),
            ('Do not transfer the file under § 12.4.7 unless approved.',
             'Do not transfer the file under § 12.4.', '7 unless approved.'),
            ('Do not move the 2.8. Blue binder unless it has been inspected.',
             'Do not move the 2.8.', 'Blue binder unless it has been inspected.'),
            ('Do not file these under § 12.4. Appendix A unless the supervisor agrees.',
             'Do not file these under § 12.4.', 'Appendix A unless the supervisor agrees.'),
            ('§ 12.4. Do not remove signed folders.',
             '§ 12.4.', 'Do not remove signed folders.'),
            ('1. Do not remove signed folders.',
             '1.', 'Do not remove signed folders.'),
            ('Do not file these records; use the temporary sleeve.',
             'Do not file these records', 'file these records; use the temporary sleeve.'),
        ]
        for text, prefix, suffix in cases:
            for q in (prefix, suffix):
                with self.subTest(quote=q):
                    source = result()
                    source['hits'] = [dict(source['hits'][0], text=text)]
                    model = Model(lambda _: {'findings': [{'kind': 'excerpt', 'supports': [
                        {'evidence_id': 'E1', 'quote': q}]}]})
                    answer = RagPipeline(Search(source), model).run('Quote the whole archive handling rule.', True)
                    self.assertEqual(answer['status'], 'original_fallback')
                    self.assertEqual(answer['reason'], 'citation_or_literal_support_rejected')
                    self.assertIn(text + ' [E1]', answer['message'])

    def test_only_relevant_sentence_keeps_verbatim_negation_not_its_neighbor(self):
        source = result()
        question = '按云汀册的存放规定，待审核副本能移至展架吗？只摘录相关完整句，保留原有换行和否定。'
        target = '不得将【待审\n核】副本移至展架。'
        text = '【贮藏】蓝签本仅在完成登记后方可移架。' + target
        source['hits'] = [dict(source['hits'][0], name='云汀册', text=text)]
        model = Model(lambda _: {'findings': [{'kind': 'excerpt', 'supports': [
            {'evidence_id': 'E1', 'quote': text}]}]})
        pipeline = RagPipeline(Search(source), model)
        answer = pipeline.run(question, True)
        self.assertEqual(answer['status'], 'composed')
        self.assertEqual(answer['message'], '云汀册 · 贮藏：' + target + ' [E1]')
        self.assertEqual(answer['draft']['findings'][0]['supports'][0]['quote'], target)
        self.assertEqual(answer['bundle']['sources'][0]['text'], text)
        self.assertIn(text, pipeline.run(question)['message'])
        self.assertEqual(model.calls, 1)

    def test_parallel_candidates_reject_unsolicited_or_cross_sentence_common_words(self):
        source = result()
        for hit, name, color in zip(source['hits'], ('松窗册', '海灯卷'), ('青', '白')):
            hit.update(name=name, text=f'【贮藏】外借前须登记。原件存入{color}色柜。')
        listing = '搜索蓝签本移架的登记要求，并列各条候选原文，务必完整保留蓝签本移架的前置条件。'
        compare = '比较松窗册与海灯卷的贮藏原文，找出完整的外借登记共同用语，并各自引用。'
        for question, phrase, expected in [
            (listing, '外借前须登记。原件存入', 'original_fallback'),
            (compare, '外借前须登记。原件存入', 'original_fallback'),
            (listing, '外借前须登记', 'original_fallback'),
            (compare, '外借前须登记', 'composed'),
            (compare, '外借前须登记。', 'composed'),
        ]:
            with self.subTest(question=question, phrase=phrase):
                def answer(p):
                    d = draft(p)
                    d['findings'][0]['phrase'] = phrase
                    return d
                model = Model(answer)
                reply = RagPipeline(Search(source), model).run(question, True)
                self.assertEqual(reply['status'], expected)
                self.assertEqual(model.calls, 1)
                for i, hit in enumerate(source['hits'], 1):
                    self.assertIn(hit['text'] + f' [E{i}]', reply['message'])
                if expected == 'original_fallback':
                    self.assertNotIn('共有原文片段', reply['message'])
                    self.assertFalse(reply['validation']['citation_and_literal_support'])
                else:
                    self.assertIn('共有原文片段：“' + phrase + '”', reply['message'])

    def test_single_sentence_filter_keeps_conditions_and_does_not_guess_between_matches(self):
        question = '原件能外借吗？仅摘录相关完整句。'
        first = '办理登记后；原件才可外借。'
        for body, expected in [(first + '副本留馆。', 'composed'),
                               (first + '节假日原件不得外借。', 'original_fallback')]:
            with self.subTest(body=body):
                source = result()
                source['hits'] = [dict(source['hits'][0], name='馆藏目录', text=body)]
                model = Model(lambda _: {'findings': [{'kind': 'excerpt', 'supports': [
                    {'evidence_id': 'E1', 'quote': body}]}]})
                reply = RagPipeline(Search(source), model).run(question, True)
                self.assertEqual(reply['status'], expected)
                self.assertIn((first if expected == 'composed' else body) + ' [E1]', reply['message'])
                self.assertEqual(model.calls, 1)

    def test_shared_sentence_quote_excludes_repeated_leading_field_label(self):
        source = result()
        text = '【贮藏】外借前请签收。回执存于东柜。'
        sentence = '外借前请签收。'
        source['hits'][0].update(name='石径志', text=text)
        source['hits'][1].update(name='青柚册', text='【贮藏】结单后清柜。' + sentence)
        model = Model(lambda _: {'findings': [{'kind': 'shared_phrase', 'phrase': '外借前请签收',
            'supports': [{'evidence_id': 'E1', 'quote': '【贮藏】' + sentence},
                         {'evidence_id': 'E2', 'quote': sentence}]}]})
        pipeline = RagPipeline(Search(source), model)
        reply = pipeline.run('比较两份记录的外借共同用语', True)
        self.assertEqual(reply['status'], 'composed')
        self.assertIn('石径志 · 贮藏：' + sentence + ' [E1]', reply['message'])
        self.assertIn('青柚册 · 贮藏：' + sentence + ' [E2]', reply['message'])
        self.assertIn('“外借前请签收” [E1][E2]', reply['message'])
        quote = reply['draft']['findings'][0]['supports'][0]['quote']
        self.assertEqual(quote, sentence)
        self.assertIn(quote, reply['bundle']['sources'][0]['text'])
        self.assertEqual(reply['bundle']['sources'][0]['text'], text)
        self.assertEqual(reply['bundle']['sources'][0]['provenance']['evidence'][0]['source']['source_pdf_page'], 2)
        self.assertIn(text + ' [E1]', pipeline.run('核对石径志原文')['message'])
        self.assertEqual(model.calls, 1)

    def test_explicit_no_shared_wording_is_not_a_request_to_extract_it(self):
        listing = '并列两份档案的保存原文，不用提炼共有用语。'
        comparison = '并列两份档案的保存原文，不要省略共同用语。'
        for q, expected in [(listing, 'original_fallback'), (comparison, 'composed')]:
            with self.subTest(question=q):
                model = Model()
                reply = RagPipeline(Search(), model).run(q, True)
                self.assertEqual(reply['status'], expected)
                self.assertEqual(model.calls, 1)
                self.assertIn('[E1]', reply['message'])
                self.assertIn('[E2]', reply['message'])
                self.assertEqual('共有原文片段' in reply['message'], expected == 'composed')
                if expected == 'original_fallback':
                    self.assertFalse(reply['validation']['citation_and_literal_support'])

    def test_original_and_fallback_expose_truncation_and_omitted_sources(self):
        source = result()
        long_text = '【贮藏】' + '原件归档清单。' * 140 + '特别说明：未经登记不得外带。'
        source['hits'][0]['text'] = long_text
        for i in range(3, 8):
            source['hits'].append(dict(source['hits'][1], name=f'合成资料{i}', entry_id=f'record-{i}'))
        model = Model()
        pipeline = RagPipeline(Search(source), model)
        for compose, expected in [(False, 'original'), (True, 'original_fallback')]:
            with self.subTest(compose=compose):
                reply = pipeline.run('核对馆藏资料原文', compose)
                self.assertEqual(reply['status'], expected)
                self.assertEqual(reply['bundle']['omitted_sources'], 1)
                self.assertTrue(reply['bundle']['sources'][0]['truncated'])
                self.assertIn('甲草 · 贮藏（节选）：', reply['message'])
                self.assertIn('乙草 · 贮藏：', reply['message'])
                self.assertIn('另有1条已检索资料未展示。', reply['message'])
                self.assertNotIn('未经登记不得外带', reply['message'])
                self.assertEqual(model.calls, 0)

    def test_multi_source_single_shared_sentence_drops_other_findings(self):
        source = result()
        target = '复核封套后；方可外借。'
        source['hits'][0].update(name='甲册', text='【贮藏】'+target+'软签夹另存。')
        source['hits'][1].update(name='乙册', text='【贮藏】回执存入南柜。'+target)
        value = {'findings': [
            {'kind': 'shared_phrase', 'phrase': '方可外借', 'supports': [
                {'evidence_id': 'E1', 'quote': '【贮藏】'+target},
                {'evidence_id': 'E2', 'quote': source['hits'][1]['text']}]},
            {'kind': 'excerpt', 'supports': [{'evidence_id': 'E1', 'quote': '软签夹另存。'}]}]}
        model = Model(lambda _: value)
        answer = RagPipeline(Search(source), model).run('比较甲乙两册的共同用语，各引对应完整一句。', True)
        self.assertEqual(answer['status'], 'composed')
        self.assertIn('“方可外借” [E1][E2]', answer['message'])
        self.assertEqual([s['quote'] for f in answer['draft']['findings'] for s in f['supports']], [target,target])
        self.assertNotIn('软签夹另存', answer['message'])
        self.assertNotIn('回执存入南柜', answer['message'])
        self.assertEqual(answer['bundle']['sources'][1]['text'], source['hits'][1]['text'])
        self.assertEqual(model.calls, 1)

    def test_multi_source_single_parallel_sentence_uses_unique_literal_selection(self):
        source = result()
        targets = ['待签回执不得装盒。','复查后；才能归柜。']
        for hit,target in zip(source['hits'],targets):
            hit['text'] = '【贮藏】先点收夹层。'+target
        full = {'kind':'parallel_records','supports':[{'evidence_id':f'E{i}','quote':s['text']}
                for i,s in enumerate(source['hits'],1)]}
        selected = {'kind':'parallel_records','supports':[{'evidence_id':f'E{i}','quote':t}
                    for i,t in enumerate(targets,1)]}
        extra = {'kind':'excerpt','supports':[{'evidence_id':'E1','quote':'先点收夹层。'}]}
        q = '并列档案原文，各摘相关完整一句，不用提炼共有用语。'
        for findings,expected in [([full,selected],'composed'),([full,selected,extra],'original_fallback')]:
            with self.subTest(expected=expected):
                model = Model(lambda _: {'findings':findings})
                reply = RagPipeline(Search(source),model).run(q,True)
                self.assertEqual(reply['status'],expected)
                self.assertEqual(model.calls,1)
                if expected=='composed':
                    self.assertEqual([s['quote'] for f in reply['draft']['findings'] for s in f['supports']],targets)
                    self.assertNotIn('先点收夹层',reply['message'])
                else:
                    self.assertIsNone(reply['draft'])
                    self.assertIn(source['hits'][0]['text'],reply['message'])

    def test_explicit_adjacent_exception_is_not_pruned_to_one_sentence(self):
        source = result()
        rules = ['换签在馆内办理。','蓝封件须在馆内换签。']
        exceptions = ['遇到对外专场，可在门厅换签。','专场外展时可带到预展区换签。']
        excerpts = [a+b for a,b in zip(rules,exceptions)]
        for s,text in zip(source['hits'],excerpts):
            s['text'] = '【贮藏】'+text+'签套另行存放。'
        expected = {'findings':[{'kind':'parallel_records','supports':[
            {'evidence_id':f'E{i}','quote':text} for i,text in enumerate(excerpts,1)]}]}
        q = '并列档案原文，各引换签主规定完整一句，并同时引用紧接着的例外说明，不用提炼共有用语。'
        model = Model(lambda _:expected)
        answer = RagPipeline(Search(source),model).run(q,True)
        self.assertEqual(answer['status'],'composed')
        for i,text in enumerate(excerpts,1):
            self.assertIn(text+f' [E{i}]',answer['message'])
        self.assertNotIn('签套另行存放。',answer['message'])
        self.assertNotIn('共有原文片段',answer['message'])
        self.assertEqual(model.calls,1)

    def test_structured_raw_value_and_pointer_not_rewritten(self):
        source=result();source['hits']=[]
        source['structured_hits']=[{'kind':'etcm_json','raw_value':'<i>Root</i>','label':'medicinal_part',
                 'source_record_id':'sid','relative_file_path':'etcm_herbs/Alpha.json','file_sha256':'sha','json_pointer':'/a/0'}]
        b=assemble(source);self.assertEqual(b['sources'][0]['text'],'<i>Root</i>')
        self.assertEqual(b['sources'][0]['provenance']['json_pointer'],'/a/0')
        with self.assertRaisesRegex(ValueError,'in full'):
            validate({'findings':[{'kind':'excerpt','supports':[{'evidence_id':'E1','quote':'Root'}]}]},b)


    def test_validation_rejection_exposes_specific_layer3_error(self):
        source = result()
        source["hits"] = [{
            "kind": "pdf_field", "entry_id": "cfr", "chunk_id": "cfr-p9-b22",
            "name": "36 CFR Part 1254 (2025)", "label": "Official text", "scope": "public_digital_pdf",
            "text": (
                "You must follow our document handling instructions in §§ 1254.36 and 1254.72. "
                "You also must follow our microfilm handling instructions in § 1254.42."
            ),
            "evidence": [{"block_id": "cfr-p9-b22", "start": 0, "end": 148}],
        }]
        q = "In the CFR rules on copying, which sections must you follow? Quote both complete sentences."
        ok_draft = {"findings": [
            {"kind": "excerpt", "supports": [{"evidence_id": "E1", "quote": "You must follow our document handling instructions in §§ 1254.36 and 1254.72."}]},
            {"kind": "excerpt", "supports": [{"evidence_id": "E1", "quote": "You also must follow our microfilm handling instructions in § 1254.42."}]},
        ]}
        passed = RagPipeline(Search(source), Model(lambda _: ok_draft)).run(q, True)
        self.assertEqual(passed["result"]["status"], "evidence_found")
        self.assertEqual(passed["status"], "composed")
        self.assertTrue(passed["validation"]["citation_and_literal_support"])
        self.assertIsNone(passed["validation"]["error"])

        cases = [
            ("mid_section_clip", {"findings": [{"kind": "excerpt", "supports": [{"evidence_id": "E1", "quote": "You must follow our document handling instructions in §§ 1254."}]}]},
             "Quote must retain a complete source sentence"),
            ("forged_citation", {"findings": [{"kind": "excerpt", "supports": [{"evidence_id": "E2", "quote": "You also must follow our microfilm handling instructions in § 1254.42."}]}]},
             "Invalid citation ownership"),
        ]
        for label, bad_draft, expected_error in cases:
            with self.subTest(label=label):
                reply = RagPipeline(Search(source), Model(lambda _: bad_draft)).run(q, True)
                self.assertEqual(reply["result"]["status"], "evidence_found")
                self.assertEqual(reply["status"], "original_fallback")
                self.assertEqual(reply["reason"], "citation_or_literal_support_rejected")
                self.assertFalse(reply["validation"]["citation_and_literal_support"])
                self.assertEqual(reply["validation"]["error"], expected_error)

if __name__=='__main__':unittest.main()
