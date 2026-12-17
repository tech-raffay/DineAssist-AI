"""Training-only data augmentation for HybridNet v2 (Lab 4 v2).

Problem found in Lab 4: in the 6,400 training samples, food item names (pizza, burger, chicken ...)
appear ONLY in the two custom intents (check_item_availability, check_item_price). The model therefore
learned the shortcut "a food name means availability or price", e.g. "I did not like the pizza" was
predicted as check_item_availability with 92.6% confidence.

Fix: add training queries for the other intents that also mention food items (complaints, reviews,
order issues, orders, cancellations, allergens, delivery, offers ...), plus extra phrasings for the two
custom intents. Validation and test data are never touched, and none of the validation/test template
phrasings are used here.
"""
import random
import pandas as pd

ITEMS = ['zinger burger', 'chicken pizza', 'beef burger', 'cheese fries', 'chicken wrap', 'pasta', 'fish sandwich',
         'garlic bread', 'chocolate cake', 'mango shake', 'grilled chicken', 'club sandwich', 'veggie pizza',
         'fried rice', 'lemonade', 'ice cream', 'chicken wings', 'brownie', 'samosa', 'milkshake',
         'chicken biryani', 'mutton karahi', 'caesar salad', 'chow mein', 'nuggets', 'paratha roll', 'coffee',
         'pepperoni pizza', 'chicken tikka', 'french fries']

TEMPLATES = {
    'file_complaint': [
        'the {item} was terrible and I want to file a complaint',
        'I want to complain about the {item} I got today',
        'my {item} was stale, how do I lodge a complaint',
        'the {item} made me sick, I need to make a complaint',
        'I am not happy with the {item} at all, where can I complain',
        'the {item} tasted awful, I want to report this to the manager'],
    'leave_review': [
        'I want to leave a review for the {item}',
        'the {item} was delicious, how do I write an opinion',
        'I did not enjoy the {item}, I want to leave a comment',
        'how can I rate the {item} I ordered yesterday',
        'I would like to give feedback on your {item}'],
    'order_issue': [
        'my {item} was missing from the order',
        'I received the wrong {item}',
        'the {item} arrived cold, I need to report a problem with my order',
        'you forgot the {item} in my delivery',
        'the {item} was spilled when my order arrived'],
    'order_food_online': [
        'I want to place an online order for a {item}',
        'please help me order two {item} for delivery',
        'add a {item} to a new online order for me',
        'I would like to order {item} online for dinner'],
    'track_order': [
        'what is the status of my {item} order',
        'track the {item} I ordered an hour ago',
        'I want to follow my {item} order online'],
    'cancel_order': [
        'cancel my {item} order please',
        'I ordered a {item} by mistake and want to cancel it',
        'please cancel the {item} I just ordered'],
    'change_order': [
        'change my {item} to a large one',
        'add one more {item} to my order',
        'remove the {item} from my online order',
        'swap the {item} in my order for something else'],
    'information_allergens': [
        'does the {item} contain nuts',
        'is the {item} gluten free',
        'what allergens are in the {item}',
        'is there dairy in your {item}'],
    'delivery_time': [
        'how long will my {item} take to arrive',
        'when will the {item} be delivered',
        'what is the delivery time for the {item} I ordered'],
    'check_offers': [
        'are there any deals on {item}',
        'do you have a discount on {item} today',
        'any combo offers with {item}'],
    'report_payment_issue': [
        'I was charged twice for the {item}',
        'my payment for the {item} failed'],
    'order_catering': [
        'I need {item} for a catering order of 50 people',
        'can you cater {item} for our office party'],
    'check_item_availability': [
        'is {item} available',
        '{item} available today?',
        'do you have {item} right now',
        'any {item} left',
        'is the {item} out of stock',
        'check if {item} is in stock',
        'can you tell me if {item} is available tonight'],
    'check_item_price': [
        '{item} price',
        'what does {item} cost',
        'how much do you charge for a {item}',
        'price of one {item}',
        'how much would two {item} cost',
        'how much money for {item}',
        'tell me the {item} rate'],
}

PER_INTENT = 60          # augmented samples per non-custom intent
PER_CUSTOM_INTENT = 80   # extra samples for each custom intent


def build(labels, seed=42):
    """Return a DataFrame with columns row_id, text, intent, label, source (training only)."""
    rng = random.Random(seed)
    rows = []
    for intent, templates in TEMPLATES.items():
        pool = [t.format(item=i) for t in templates for i in ITEMS]
        rng.shuffle(pool)
        n = PER_CUSTOM_INTENT if intent.startswith('check_item_') else PER_INTENT
        for j, text in enumerate(pool[:n]):
            rows.append(dict(row_id=f'aug:{intent}:{j}', text=text, intent=intent, label=labels[intent], source='augmented'))
    return pd.DataFrame(rows)
