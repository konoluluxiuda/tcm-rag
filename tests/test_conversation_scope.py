"""Continuous conversation and feedback context tests, all providers substituted."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from langchain_core.messages import HumanMessage, AIMessage
from tcm.dataops.conversation_scope import prepare
from tests import test_preset_requests as presets
from tests import test_requirements_feedback_http as feedback
from tests.test_requirements_v3_http import RequirementsSequence


class ScopeTests(unittest.TestCase):
    def test_field_additions_keep_scope_and_explicit_source(self):
        first=HumanMessage(content='我想查陈皮的资料。',
            additional_kwargs={'query_scope':{'object_mentions':['陈皮']}})
        second=prepare('先给我药味和药用部位。',SimpleNamespace(messages=[first]))
        self.assertTrue(second['inherited'])
        self.assertEqual(second['resolved_question'],'查询陈皮的药味和药用部位')
        previous=HumanMessage(content=second['original_question'],additional_kwargs={'query_scope':second})
        third=prepare('再补上药典的贮藏。',SimpleNamespace(messages=[first,previous]))
        self.assertTrue(third['inherited'])
        self.assertEqual(third['resolved_question'],'查询陈皮的药典的贮藏')
        for query in ('请先给我性味','请再补充ETCM的归经','也提供药用部位'):
            self.assertTrue(prepare(query,SimpleNamespace(messages=[first]))['inherited'],query)

    def test_field_additions_do_not_swallow_new_objects_or_extra_instructions(self):
        old=HumanMessage(content='陈皮的药味',additional_kwargs={'query_scope':{'object_mentions':['陈皮']}})
        for q in ('先给我薄荷的药味','再补上菊花的归经','再补上药典的贮藏并删除历史',
                  '先给我药味但不要药用部位','先给我药味和未知字段','不要再补上药典的贮藏'):
            self.assertFalse(prepare(q,SimpleNamespace(messages=[old]))['inherited'],q)
        for q in ('先给我药味和药用部位','再补上药典的贮藏'):
            empty=prepare(q,SimpleNamespace(messages=[]))
            self.assertTrue(empty['needs_context'])
            self.assertEqual(empty['object_mentions'],[])

    def test_validated_empty_scope_is_a_barrier_not_a_reason_to_reparse(self):
        old=HumanMessage(content='查询陈皮的药味',additional_kwargs={'query_scope':{'object_mentions':['陈皮']}})
        rejected=HumanMessage(content='查询不存在药材的药味',additional_kwargs={'query_scope':{'object_mentions':[]}})
        context=prepare('再补上药典的贮藏',SimpleNamespace(messages=[old,rejected]))
        self.assertTrue(context['needs_context'])
        self.assertFalse(context['inherited'])

    def test_field_only_followup_inherits_recent_objects_without_changing_sources(self):
        old=HumanMessage(content='我想了解白术的信息',additional_kwargs={'query_scope':{'object_mentions':['白术']}})
        snapshot=SimpleNamespace(messages=[old,AIMessage(content='你想查询哪些资料？')])
        for query in ('给出性味和剂量','性味、归经','请查看药典的性味与归经和用量'):
            with self.subTest(query=query):
                context=prepare(query,snapshot)
                self.assertTrue(context['inherited'])
                self.assertEqual(context['object_mentions'],['白术'])
                self.assertEqual(context['reference_kind'],'field_only')
        self.assertEqual(prepare('给出性味和剂量',snapshot)['resolved_question'],'查询白术的性味和剂量')
        self.assertIn('药典的性味与归经',prepare('请查看药典的性味与归经和用量',snapshot)['resolved_question'])
        for query in ('给出黄芪的性味','给出性味和剂量并替我开方','不要性味只要剂量','换个话题'):
            self.assertFalse(prepare(query,snapshot)['inherited'],query)
        for messages in ([],[old,HumanMessage(content='换个话题')]):
            self.assertTrue(prepare('给出性味和剂量',SimpleNamespace(messages=messages))['needs_context'])

    def test_short_reference_and_natural_intro(self):
        old=HumanMessage(content='我想了解牛膝和牡丹皮的资料。')
        context=prepare('这两味的性味和归经',SimpleNamespace(messages=[old]))
        self.assertTrue(context['inherited'])
        self.assertEqual(context['object_mentions'],['牛膝','牡丹皮'])
        self.assertTrue(prepare('这三味的性味',SimpleNamespace(messages=[old]))['needs_context'])
        self.assertTrue(prepare('这两味的性味',SimpleNamespace(messages=[]))['needs_context'])

    def test_latest_turn_only_and_count_must_match(self):
        old=HumanMessage(content='给出白术和黄芪的相关信息')
        self.assertEqual(prepare('这两个草药的性味是什么',SimpleNamespace(messages=[old]))['resolved_question'],
                         '查询白术和黄芪的性味')
        for messages in [[],[old,HumanMessage(content='换个话题')],[HumanMessage(content='查看白术的科名')]]:
            self.assertTrue(prepare('这两个草药的性味是什么',SimpleNamespace(messages=messages))['needs_context'])
        self.assertFalse(prepare('查看丹参的性味',SimpleNamespace(messages=[old]))['inherited'])


class ConversationHTTPTests(unittest.TestCase):
    setUp = presets.PresetHTTPTests.setUp
    wait = presets.PresetHTTPTests.wait
    def test_field_only_reply_also_reaches_fixed_template_without_model(self):
        with patch.dict('os.environ',{'ENABLE_DATAOPS_RESEARCH_GOAL_MODEL':'0'}):
            first=self.client.post('/chat',json={'query':'我想了解Alpha的信息','request_key':'local-fields-first'})
            self.assertEqual(first.json()['assistant']['status'],'clarification_needed',first.text)
            second=self.client.post('/chat',json={'query':'给出性味','request_key':'local-fields-second'})
        self.assertEqual(second.json()['status'],'success',second.text)
        self.assertEqual(second.json()['model_calls'],0)
        self.assertEqual({step['route']['request']['field'] for step in second.json()['answer_steps']},{'properties','flavors'})

    def test_clarification_then_pronoun_then_repeat_keeps_both_objects(self):
        import app
        q='给出Alpha和Beta的相关信息'
        first=self.client.post('/chat',json={'query':q,'request_key':'scope-first'})
        self.assertEqual(first.status_code,200,first.text)
        self.assertEqual(first.json()['assistant']['status'],'clarification_needed')
        again_first=self.client.post('/chat',json={'query':q,'request_key':'scope-first'})
        self.assertEqual(again_first.status_code,200,again_first.text)
        snapshot=app.agent_runtime.memory.load(self.client.cookies.get(app.SESSION_COOKIE_NAME))
        self.assertEqual([m.content for m in snapshot.messages if isinstance(m,HumanMessage)].count(q),1)
        body={'query':'这两个草药的性味是什么','request_key':'scope-follow'}
        second=self.client.post('/chat',json=body)
        self.assertEqual(second.status_code,200,second.text)
        self.assertEqual(second.json()['status'],'success',second.text)
        self.assertEqual(len(second.json()['answer_steps']),4)
        self.assertEqual({s['route']['request']['name'] for s in second.json()['answer_steps']},{'Alpha','Beta'})
        again=self.client.post('/chat',json=body)
        self.assertEqual(again.status_code,200,again.text)
        self.assertTrue(again.json()['replayed'])
        third=self.client.post('/chat',json={'query':'这两个草药的科名是什么','request_key':'scope-next'})
        self.assertEqual(len(third.json()['answer_steps']),2,third.text)
        snapshot=app.agent_runtime.memory.load(self.client.cookies.get(app.SESSION_COOKIE_NAME))
        self.assertIn(q,[m.content for m in snapshot.messages if isinstance(m,HumanMessage)])

    def test_pronoun_without_context_never_binds(self):
        response=self.client.post('/chat',json={'query':'这两个草药的性味是什么','request_key':'scope-empty'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['assistant']['status'],'clarification_needed')
        self.assertNotIn('answer_steps',response.json())

    def test_rejected_request_persists_and_other_session_cannot_inherit(self):
        import app
        q='给出Alpha和Beta的未知资料'
        with patch.dict('os.environ',{'ENABLE_DATAOPS_RESEARCH_GOAL_MODEL':'0'}), \
             patch('app.resolve_tool_request',return_value=None), \
             patch('app.can_auto_plan',return_value=False),patch('app.can_plan_intent',return_value=False):
            body={'query':q,'request_key':'scope-rejected'}
            rejected=self.client.post('/chat',json=body)
            self.assertEqual(rejected.status_code,403,rejected.text)
            rejected=self.client.post('/chat',json=body)
            self.assertEqual(rejected.status_code,403,rejected.text)
        from agents.conversation_store import ConversationStore
        store=ConversationStore(app.agent_runtime.memory.path)
        snapshot=store.load(self.client.cookies.get(app.SESSION_COOKIE_NAME))
        self.assertEqual([m.content for m in snapshot.messages if isinstance(m,HumanMessage)].count(q),1)
        reply=self.client.post('/chat',json={'query':'这两个草药的性味是什么','request_key':'scope-after-rejected'})
        self.assertEqual(reply.json()['status'],'success',reply.text)
        self.client.cookies.clear()
        self.client.get('/conversation')
        reply=self.client.post('/chat',json={'query':'这两个草药的性味是什么','request_key':'scope-after-rejected'})
        self.assertEqual(reply.json()['assistant']['status'],'clarification_needed',reply.text)

    def test_explicit_unqualified_properties(self):
        r=self.client.post('/chat',json={'query':'分别告诉我Alpha和Beta的性味','request_key':'scope-explicit'})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(r.json()['answer_steps']),4,r.text)


class FeedbackContextHTTPTests(unittest.TestCase):
    setUp = feedback.FeedbackHTTPTests.setUp
    wait = feedback.FeedbackHTTPTests.wait
    def test_catalog_scope_survives_clarification_and_replay(self):
        import app
        good=feedback.draft()
        pending={**good,'status':'needs_input','requirements':[], 'unresolved':['需要哪些字段 family？']}
        model=RequirementsSequence(pending,good,good)
        inputs=[];invoke=model.invoke
        def capture(messages):
            inputs.append(json.loads(messages[-1]['content']))
            return invoke(messages)
        model.invoke=capture
        body={'query':'我想了解Alpha和Beta的资料。','request_key':'natural-scope'}
        with patch('tcm.dataops.research_model.configured_model',return_value=model):
            first=self.client.post('/chat',json=body)
            self.assertEqual(first.status_code,200,first.text)
            self.assertNotIn('family',first.json()['assistant']['message'])
            again=self.client.post('/chat',json=body)
            self.assertEqual(again.status_code,200,again.text)
            snapshot=app.agent_runtime.memory.load(self.client.cookies.get(app.SESSION_COOKIE_NAME))
            human=[m for m in snapshot.messages if isinstance(m,HumanMessage)][-1]
            self.assertEqual(human.additional_kwargs['query_scope']['object_mentions'],['Alpha','Beta'])
            second=self.client.post('/chat',json={'query':'这两味的药用部位','request_key':'short-scope'})
            self.assertEqual(second.json()['status'],'success',second.text)
        self.assertEqual(model.calls,3)

        self.assertEqual(len(second.json()['answer_steps']),2)
        for payload in inputs[1:]:
            scope=payload['tool_observations']['conversation_scope']
            self.assertTrue(scope['inherited'])
            self.assertEqual(scope['object_mentions'],['Alpha','Beta'])

    def test_feedback_receives_failed_turn_context_in_initial_and_review(self):
        good=feedback.draft()
        pending={**good,'status':'needs_input','requirements':[], 'unresolved':['需要哪些属性？']}
        model=RequirementsSequence(pending,good,good)
        inputs=[]
        original=model.invoke
        def invoke(messages):
            inputs.append(json.loads(messages[-1]['content']))
            return original(messages)
        model.invoke=invoke
        with patch('tcm.dataops.research_model.configured_model',return_value=model):
            first=self.client.post('/chat',json={'query':'分别告诉我Alpha和Beta的属性','request_key':'feedback-scope-first'})
            self.assertEqual(first.json()['assistant']['status'],'clarification_needed',first.text)
            second=self.client.post('/chat',json={'query':'这两个草药的药用部位是什么','request_key':'feedback-scope-next'})
        self.assertEqual(second.status_code,200,second.text)
        self.assertEqual(second.json()['status'],'success',second.text)
        self.assertEqual(len(second.json()['answer_steps']),2)
        for payload in inputs[1:]:
            scope=payload['tool_observations']['conversation_scope']
            self.assertEqual(scope['object_mentions'],['Alpha','Beta'])
            self.assertTrue(scope['inherited'])
            self.assertEqual(payload['question'],'这两个草药的药用部位是什么')
        self.assertEqual(model.calls,3)


class FieldOnlyFeedbackHTTPTests(unittest.TestCase):
    setUp = presets.PresetHTTPTests.setUp
    wait = presets.PresetHTTPTests.wait

    def test_addition_words_reach_w_with_scope_and_keep_three_turn_history(self):
        import app
        good={'version':'requirements-v2','status':'ready','operation':'new',
              'objects':[{'ref':'o1','mention':'Alpha'}],
              'requirements':[{'id':'r1','kind':'read_fields','object_refs':['o1'],'fields':[
                  {'namespace':'etcm','name':'flavors'},{'namespace':'etcm','name':'medicinal_part'}]}],
              'delivery':{'form':'answer'},'unresolved':[]}
        pending={**good,'status':'needs_input','requirements':[],'unresolved':['请指定资料字段。']}
        storage={**good,'requirements':[{'id':'r1','kind':'read_fields','object_refs':['o1'],
                                      'fields':[{'namespace':'pharmacopoeia','name':'贮藏'}]}]}
        model=RequirementsSequence(pending,good,good,storage,storage)
        invoke=model.invoke;inputs=[]
        def capture(messages):
            payload=json.loads(messages[-1]['content']);inputs.append(payload)
            if len(inputs)>1:
                scope=payload['tool_observations']['conversation_scope']
                self.assertTrue(scope['inherited'])
                self.assertEqual(scope['object_mentions'],['Alpha'])
                self.assertEqual(payload['allowed_names'],['Alpha'])
            return invoke(messages)
        model.invoke=capture
        with patch.dict('os.environ',{'DATAOPS_UNDERSTANDING_POLICY':'requirements_feedback_v1',
                'ENABLE_DATAOPS_RESEARCH_GOAL_MODEL':'1','ENABLE_DATAOPS_RESULT_FEEDBACK':'0'}), \
                patch('tcm.dataops.research_model.configured_model',return_value=model):
            first=self.client.post('/chat',json={'query':'我想查Alpha的资料。','request_key':'addition-first'})
            self.assertEqual(first.json()['assistant']['status'],'clarification_needed')
            second=self.client.post('/chat',json={'query':'先给我药味和药用部位。','request_key':'addition-second'})
            self.assertEqual(second.json()['status'],'success',second.text)
            self.assertEqual({s['route']['request']['field'] for s in second.json()['answer_steps']},{'flavors','medicinal_part'})
            body={'query':'再补上药典的贮藏。','request_key':'addition-third'}
            third=self.client.post('/chat',json=body)
            self.assertEqual(third.json()['answer_steps'][0]['route']['request']['question'],'Alpha的贮藏',third.text)
            replay=self.client.post('/chat',json=body)
            self.assertEqual(replay.json()['model_calls'],0)
            history=self.client.get('/conversation').json()
            self.assertEqual(sum('answer_delivery' in m for m in history['messages']),2)
            self.assertEqual(model.calls,5)
            self.client.cookies.clear();self.client.get('/conversation')
            empty=self.client.post('/chat',json={'query':body['query'],'request_key':'addition-other-owner'})
            self.assertEqual(empty.json()['assistant']['status'],'clarification_needed',empty.text)
            self.assertEqual(model.calls,5)
            self.assertEqual([p.get('operation_context') for p in inputs[1:]], [
                {'bound_parent_table':False,'allowed_operations':['new']},
            ] * 4)

    def test_chat_rejects_table_append_returned_for_field_followup_without_parent(self):
        pending={'version':'requirements-v2','status':'needs_input','operation':'new',
                 'objects':[{'ref':'o1','mention':'Alpha'}],'requirements':[],
                 'delivery':{'form':'answer'},'unresolved':['请指定资料字段。']}
        for form, calls in [('answer',2),('table',1)]:
            with self.subTest(form=form):
                self.client.cookies.clear()
                self.client.get('/conversation')
                bad={**pending,'status':'ready','operation':'append_fields',
                     'requirements':[{'id':'r1','kind':'read_fields','object_refs':['o1'],
                                      'fields':[{'namespace':'etcm','name':'family'}]}],
                     'delivery':{'form':form,**({'row_policy':'keep_all'} if form=='table' else {})},
                     'unresolved':[]}
                model=RequirementsSequence(pending,bad,bad)
                with patch.dict('os.environ',{'DATAOPS_UNDERSTANDING_POLICY':'requirements_feedback_v1',
                        'ENABLE_DATAOPS_RESEARCH_GOAL_MODEL':'1','ENABLE_DATAOPS_RESULT_FEEDBACK':'0'}), \
                        patch('tcm.dataops.research_model.configured_model',return_value=model):
                    self.assertEqual(self.client.post('/chat',json={'query':'我想查Alpha的资料。',
                        'request_key':'append-guard-intro-'+form}).json()['assistant']['status'],'clarification_needed')
                    reply=self.client.post('/chat',json={'query':'请再补充ETCM科名。',
                        'request_key':'append-guard-query-'+form})
                self.assertEqual(reply.status_code,200,reply.text)
                self.assertEqual(reply.json()['assistant']['status'],'clarification_needed')
                self.assertNotIn('answer_steps',reply.json())
                self.assertEqual(model.calls,1+calls)

    def test_field_reply_reaches_model_with_object_and_delivers_both_sources(self):
        good={'version':'requirements-v2','status':'ready','operation':'new',
              'objects':[{'ref':'o1','mention':'Alpha'}],
              'requirements':[{'id':'r1','kind':'read_fields','object_refs':['o1'],'fields':[
                  {'namespace':'etcm','name':'properties'},{'namespace':'etcm','name':'flavors'},
                  {'namespace':'pharmacopoeia','name':'用法与用量'}]}],
              'delivery':{'form':'answer'},'unresolved':[]}
        pending={**good,'status':'needs_input','requirements':[],'unresolved':['请指定资料字段。']}
        model=RequirementsSequence(pending,good,good)
        inputs=[];invoke=model.invoke
        def capture(messages):
            inputs.append(json.loads(messages[-1]['content']))
            return invoke(messages)
        model.invoke=capture
        with patch.dict('os.environ',{'DATAOPS_UNDERSTANDING_POLICY':'requirements_feedback_v1',
                'ENABLE_DATAOPS_RESEARCH_GOAL_MODEL':'1','ENABLE_DATAOPS_RESULT_FEEDBACK':'0'}), \
                patch('tcm.dataops.research_model.configured_model',return_value=model):
            first=self.client.post('/chat',json={'query':'我想了解Alpha的信息','request_key':'fields-first'})
            self.assertEqual(first.json()['assistant']['status'],'clarification_needed',first.text)
            body={'query':'给出性味和剂量','request_key':'fields-next'}
            reply=self.client.post('/chat',json=body)
            self.assertEqual(reply.status_code,200,reply.text)
            steps=reply.json()['answer_steps']
            self.assertEqual(len(steps),3)
            self.assertEqual({s['route']['request'].get('field') for s in steps if s['tool']=='herb'}, {'properties','flavors'})
            self.assertEqual([s['route']['request']['question'] for s in steps if s['tool']=='research'], ['Alpha的用法与用量'])
            again=self.client.post('/chat',json=body)
            self.assertTrue(again.json()['replayed'],again.text)
            self.assertEqual(model.calls,3)
            self.client.cookies.clear();self.client.get('/conversation')
            empty=self.client.post('/chat',json={'query':'给出性味和剂量','request_key':'fields-empty'})
            self.assertEqual(empty.json()['assistant']['status'],'clarification_needed',empty.text)
            self.assertEqual(model.calls,3)
        for payload in inputs[1:]:
            scope=payload['tool_observations']['conversation_scope']
            self.assertTrue(scope['inherited'])
            self.assertEqual(scope['object_mentions'],['Alpha'])
            self.assertEqual(scope['resolved_question'],'查询Alpha的性味和剂量')


class ClarificationPresentationTests(unittest.TestCase):
    def test_internal_details_stay_out_of_user_message_without_changing_proposal(self):
        from tcm.dataops.chat import clarification_message
        proposal={'issues':['对象缺失：object_mentions=[]、inherited=false；需要 etcm:flavors。']}
        self.assertEqual(clarification_message('先给我药味',{'object_mentions':[]},proposal),
                         '请告诉我要查询的药名，以及需要哪些资料（如药味、药用部位或贮藏）。')
        self.assertIn('object_mentions',proposal['issues'][0])
        self.assertNotIn('etcm:',clarification_message('补充信息',{'object_mentions':['陈皮']},proposal))
        ordinary={'issues':['“来源”指药材基原，还是引用出处？']}
        self.assertEqual(clarification_message('陈皮的来源',{'object_mentions':['陈皮']},ordinary),ordinary['issues'][0])
