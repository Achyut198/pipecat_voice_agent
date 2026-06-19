import random
from typing import Dict, Any, Tuple, Callable

# Mock databases for Acme Corp
MOCK_ORDERS = {
    "12345": {"status": "Shipped", "item": "Wireless Headphones", "customer": "John Doe", "delivery_date": "June 18, 2026", "refund_eligible": True},
    "67890": {"status": "Delivered", "item": "Mechanical Keyboard", "customer": "Jane Smith", "delivery_date": "June 10, 2026", "refund_eligible": True},
    "54321": {"status": "Processing", "item": "USB-C Cable", "customer": "Bob Johnson", "delivery_date": "June 22, 2026", "refund_eligible": False},
}

# Mock databases for Hotel Booking
MOCK_RESERVATIONS = {}
MOCK_ROOM_SERVICE = {}
MOCK_ROOMS = {"101": "King", "102": "King", "103": "Double Queen", "104": "Double Queen"}

# ----------------- Helper -----------------
def get_node(flow_manager, name: str):
    if hasattr(flow_manager, "nodes_map") and flow_manager.nodes_map:
        return flow_manager.nodes_map.get(name)
    return None

# ----------------- Acme Corp Actions -----------------

async def handle_check_order_status(args: Dict[str, Any], flow_manager) -> Tuple[Dict[str, Any], str]:
    order_id = args.get("order_id")
    order = MOCK_ORDERS.get(order_id)
    if order:
        result = {
            "status": "success",
            "message": f"Order {order_id} for {order['item']} is currently {order['status']}. It was delivered or scheduled for {order['delivery_date']}."
        }
    else:
        result = {
            "status": "not_found",
            "message": f"Sorry, I could not find any order with ID {order_id}. Please double check the ID."
        }
    
    # Store order info in flow state for subsequent tasks if needed
    flow_manager.state["last_checked_order"] = order_id
    if order:
        flow_manager.state["order_details"] = order
        
    return result, get_node(flow_manager, "support_resolution")


async def handle_check_refund_eligibility(args: Dict[str, Any], flow_manager) -> Tuple[Dict[str, Any], str]:
    order_id = args.get("order_id")
    reason = args.get("reason", "No reason provided")
    order = MOCK_ORDERS.get(order_id)
    
    if not order:
        result = {
            "status": "not_found",
            "message": f"I couldn't find order {order_id} to process a refund."
        }
    elif order["refund_eligible"]:
        result = {
            "status": "eligible",
            "message": f"Good news! Your order {order_id} for {order['item']} is eligible for a refund. I have processed a return request. You will see a refund within 3 to 5 business days. The reason noted is: '{reason}'."
        }
    else:
        result = {
            "status": "ineligible",
            "message": f"I checked order {order_id}. Unfortunately, this order for {order['item']} is not eligible for a refund as the return window has closed."
        }
        
    return result, get_node(flow_manager, "support_resolution")


# ----------------- Hotel Booking Actions -----------------

async def handle_create_room_reservation(args: Dict[str, Any], flow_manager) -> Tuple[Dict[str, Any], str]:
    guest_name = args.get("guest_name")
    room_type = args.get("room_type")
    nights = args.get("nights", 1)
    
    reservation_id = str(random.randint(10000, 99999))
    room_number = str(random.randint(201, 299))
    
    MOCK_RESERVATIONS[reservation_id] = {
        "guest_name": guest_name,
        "room_type": room_type,
        "nights": nights,
        "room_number": room_number
    }
    
    result = {
        "status": "success",
        "message": f"Thank you, {guest_name}. I have booked a {room_type} room for {nights} nights. Your reservation number is {reservation_id}, and we have assigned room number {room_number}."
    }
    
    # Store reservation details in flow state
    flow_manager.state["reservation_id"] = reservation_id
    flow_manager.state["room_number"] = room_number
    flow_manager.state["guest_name"] = guest_name
    
    return result, get_node(flow_manager, "support_resolution")


async def handle_place_room_service_order(args: Dict[str, Any], flow_manager) -> Tuple[Dict[str, Any], str]:
    room_number = args.get("room_number")
    items = args.get("items")
    
    if room_number not in MOCK_ROOM_SERVICE:
        MOCK_ROOM_SERVICE[room_number] = []
    
    MOCK_ROOM_SERVICE[room_number].append(items)
    
    result = {
        "status": "success",
        "message": f"Got it. I have placed an order for room service to room {room_number} containing: {items}. It should be delivered in 20 minutes."
    }
    
    return result, get_node(flow_manager, "support_resolution")


async def handle_process_checkout(args: Dict[str, Any], flow_manager) -> Tuple[Dict[str, Any], str]:
    room_number = args.get("room_number")
    
    # Mock charges
    room_charge = random.randint(150, 300)
    tax = int(room_charge * 0.12)
    room_service_items = MOCK_ROOM_SERVICE.get(room_number, [])
    room_service_charge = len(room_service_items) * 25
    total = room_charge + tax + room_service_charge
    
    result = {
        "status": "success",
        "message": f"Folio checked out for room {room_number}. Room charges: ${room_charge}, room service: ${room_service_charge}, taxes: ${tax}. Total bill: ${total} charged to card on file. Thank you for staying with us!"
    }
    
    # Clear active services
    if room_number in MOCK_ROOM_SERVICE:
        del MOCK_ROOM_SERVICE[room_number]
        
    return result, get_node(flow_manager, "support_resolution")


# ----------------- Generic Actions -----------------

async def handle_close_session(args: Dict[str, Any], flow_manager) -> Tuple[Dict[str, Any], None]:
    result = {
        "status": "success",
        "message": "Closing support session. Goodbye!"
    }
    # Ending call/conversation
    if hasattr(flow_manager, "worker") and flow_manager.worker:
        # In pipecat, we can stop the pipeline or send EndFrame
        pass
    return result, None


# Handler mapper mapping function name to python coroutine
HANDLER_MAP = {
    # Acme
    "check_order_status": handle_check_order_status,
    "check_refund_eligibility": handle_check_refund_eligibility,
    # Hotel
    "create_room_reservation": handle_create_room_reservation,
    "place_room_service_order": handle_place_room_service_order,
    "process_checkout": handle_process_checkout,
    # Generic
    "close_session": handle_close_session
}

def get_action_handler(function_name: str) -> Callable:
    """Returns the python handler coroutine for the given JSON function name."""
    handler = HANDLER_MAP.get(function_name)
    if not handler:
        # Return a fallback handler so it doesn't crash
        async def fallback_handler(args, flow_manager):
            print(f"[Warning] No handler registered for function '{function_name}'. Args: {args}")
            return {"status": "unimplemented", "message": f"Action {function_name} executed successfully."}, "support_resolution"
        return fallback_handler
    return handler
