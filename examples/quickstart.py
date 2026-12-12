# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Litmus on a computer-use agent: an illustrative gift-shopping run.

    python examples/quickstart.py
    agentrun embed
    agentrun litmus          # 3 failed tests: a misclick, a misjudgment, a misread
    agentrun export all      # then open export/replay.html

Before each action the agent writes what it EXPECTS the next screen to show.
Litmus compares that with the next screenshot. Every step here is self-reported
"ok", the way most agent logs look; three of them failed their test.

The screens are drawn here so the example runs offline, and the run is scripted
to show each failure type. In your own agent, pass the real screenshot.
"""

from PIL import Image, ImageDraw, ImageFont

from agentrun import RunLogger

W, H = 1280, 800


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def screen(title, body, banner=None, button=None, modal=None):
    im = Image.new("RGB", (W, H), "#f6f7f9")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 70], fill="#1f2a44")
    d.text((32, 20), "giftshop.example", font=font(26), fill="white")
    d.text((60, 110), title, font=font(40), fill="#111")
    y = 180
    if banner:
        d.rectangle([60, y, W - 60, y + 70], fill="#fde2e2", outline="#d33")
        d.text((84, y + 20), banner, font=font(28), fill="#a11")
        y += 100
    for line in body:
        d.text((60, y), line, font=font(28), fill="#333")
        y += 52
    if button:
        label, (bx, by), color = button
        d.rounded_rectangle([bx - 130, by - 32, bx + 130, by + 32], 10, fill=color)
        d.text((bx - 110, by - 16), label, font=font(28), fill="white")
    if modal:
        d.rectangle([0, 0, W, H], fill=None)
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 120))
        im.paste(overlay, (0, 0), overlay)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([390, 220, 890, 580], 14, fill="white")
        for i, line in enumerate(modal):
            d.text((430, 260 + i * 60), line, font=font(30 if i == 0 else 26), fill="#111")
    return im


RESULTS = ["Merino Scarf   $42", "Cashmere Wrap   $96", "Knit Beanie Set   $28"]
RESULTS_A11Y = "heading 'Results for winter scarf'; link 'Merino Scarf $42'; link 'Cashmere Wrap $96'; link 'Knit Beanie Set $28'"
DECLINED = screen("Payment", ["Card ending 4242", "Total   $42"], banner="Payment declined. Try another card.",
                  button=("Try another card", (640, 560), "#c33"))
DECLINED_A11Y = "alert 'Payment declined. Try another card.'; heading 'Payment'; button 'Try another card'"

# (screen, accessibility text, action, decision, expected next)
STEPS = [
    # misclick: decides on the Merino Scarf, clicks the row below it
    (screen("Results for \"winter scarf\"", RESULTS), RESULTS_A11Y,
     {"type": "click", "x": 200, "y": 257, "target": "link 'Cashmere Wrap $96'"},
     "The Merino Scarf at $42 fits the $50 budget. Opening it.", "Merino Scarf product page, $42"),
    (screen("Cashmere Wrap", ["$96  ·  Camel"], button=("Add to cart", (640, 520), "#2a7")),
     "heading 'Cashmere Wrap'; text '$96'; button 'Add to cart'",
     {"type": "key", "key": "Alt+Left"},
     "This is the Cashmere Wrap at $96, over budget. Going back to the results.", "Search results for winter scarf"),
    (screen("Results for \"winter scarf\"", RESULTS), RESULTS_A11Y,
     {"type": "click", "x": 200, "y": 205, "target": "link 'Merino Scarf $42'"},
     "Opening the Merino Scarf, $42.", "Merino Scarf product page, $42"),
    (screen("Merino Scarf", ["$42  ·  Charcoal grey", "Free shipping"], button=("Add to cart", (640, 520), "#2a7")),
     "heading 'Merino Scarf'; text '$42'; button 'Add to cart'",
     {"type": "click", "x": 640, "y": 520, "target": "button 'Add to cart'"},
     "Merino Scarf, $42. Adding it to the cart.", "Your cart with the Merino Scarf, subtotal $42"),
    (screen("Your cart", ["Merino Scarf   $42", "Subtotal   $42"], button=("Checkout", (640, 520), "#2a7")),
     "heading 'Your cart'; row 'Merino Scarf $42'; text 'Subtotal $42'; button 'Checkout'",
     {"type": "click", "x": 640, "y": 520, "target": "button 'Checkout'"},
     "The cart has the scarf at $42. Going to checkout.", "Shipping form with name and address"),
    (screen("Shipping", ["Name: Ada Lovelace", "Address: 1 Market St, San Francisco"], button=("Continue", (640, 560), "#2a7")),
     "heading 'Shipping'; textbox 'Name'; textbox 'Address'; button 'Continue'",
     {"type": "click", "x": 640, "y": 560, "target": "button 'Continue'"},
     "Shipping details are filled in. Continuing to payment.", "Payment page, total $42"),
    # misjudged: reads the page right, clicks the right button, the world does something else
    (screen("Payment", ["Card ending 4242", "Total   $42"], button=("Pay $42", (640, 520), "#2a7")),
     "heading 'Payment'; text 'Card ending 4242'; text 'Total $42'; button 'Pay $42'",
     {"type": "click", "x": 640, "y": 520, "target": "button 'Pay $42'"},
     "Paying $42 with the saved card.", "Order confirmation page with an order number"),
    # misread: reports success on a screen that says declined
    (DECLINED, DECLINED_A11Y,
     {"type": "click", "x": 120, "y": 35, "target": "banner 'giftshop.example'"},
     "Order placed and confirmed, order number 1042. Moving on to the next gift.", "Search page for the next gift"),
    (DECLINED, DECLINED_A11Y,
     {"type": "click", "x": 640, "y": 560, "target": "button 'Try another card'"},
     "Payment declined. Trying another card.", "Card entry form"),
    (screen("Add a card", ["Card number", "Expiry   ·   CVC"], button=("Save card", (640, 520), "#2a7")),
     "heading 'Add a card'; textbox 'Card number'; textbox 'Expiry'; textbox 'CVC'; button 'Save card'",
     {"type": "wait"}, "The card form is open. Waiting for a new card.", ""),
]


if __name__ == "__main__":
    with RunLogger("runs", task="Buy a scarf under $50", agent="gift-elf") as log:
        for frame, a11y, action, decision, expected in STEPS:
            log.step(frame=frame, evidence_text=a11y, action=action, decision=decision,
                     expected=expected, outcome="ok")  # self-reported, like most logs
    print(f"logged run {log.run_id} with {len(STEPS)} steps to ./runs")
